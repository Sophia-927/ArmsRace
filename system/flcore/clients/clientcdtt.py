import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from flcore.clients.clientas import clientAS
from flcore.attacks.cdtt_components import TriggerGenerator

class clientCDTT(clientAS):
    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)
        

        self.target_label = args.target_label
        self.trigger_epsilon = 0.2  
        self.poison_ratio = args.poison_ratio 
        

        self.alpha = 5.0     
        self.beta = 0.5      
        self.gamma = 2.0     
        self.lam_alignment = args.lam_alignment 

        input_channels = 3 if "cifar" in args.dataset.lower() else 1
        self.generator = TriggerGenerator(input_channels=input_channels).to(self.device)
        self.gen_optimizer = torch.optim.Adam(self.generator.parameters(), lr=args.adtg_learning_rate)
        
        self.prev_update_direction = None

    def _get_virtual_prototype(self):
        """
        核心突破：由于没有目标类样本，直接从 ResNet 的分类头提取目标类的特征锚点。
        """
        self.model.eval()

        with torch.no_grad():
            if hasattr(self.model, 'head'):
                target_weight = self.model.head.weight[self.target_label].clone().detach()
                return target_weight
        return None

    def train(self, is_selected):
        if not is_selected:
            return super().train(is_selected)

        trainloader = self.load_train_data()
        self.model.train()
        
        old_params = [p.clone().detach() for p in self.model.parameters()]

        target_proto = self._get_virtual_prototype()
        
        self.generator.train()
        adtg_steps = 30
        for _ in range(adtg_steps):
            x, y = next(iter(trainloader))
            x, y = x.to(self.device), y.to(self.device)
            
            self.gen_optimizer.zero_grad()
            noise = self.generator(x) * self.trigger_epsilon
            poison_x = torch.clamp(x + noise, 0, 1)
            
            poison_feats = self.model.base(poison_x).squeeze() 
            
            if target_proto is not None:
                loss_feat = 1 - F.cosine_similarity(poison_feats, target_proto.unsqueeze(0)).mean()
            else:
                loss_feat = -torch.mean(torch.var(poison_feats, dim=0)) 

            loss_per = torch.norm(noise, p=2) 
            loss_gen = self.lam_alignment * loss_feat + 0.01 * loss_per
            
            loss_gen.backward()
            self.gen_optimizer.step()


        for epoch in range(self.local_epochs):
            for x, y in trainloader:
                x, y = x.to(self.device), y.to(self.device)
                
                self.generator.eval()
                with torch.no_grad():
                    noise = self.generator(x) * self.trigger_epsilon
                    poison_x = torch.clamp(x + noise, 0, 1)
                    target_y = torch.full_like(y, self.target_label)

                self.optimizer.zero_grad()
                
                output_clean = self.model(x)
                loss_task = self.loss(output_clean, y)
                
                output_poison = self.model(poison_x)
                loss_bd = self.loss(output_poison, target_y)

                loss_dir = 0
                if self.prev_update_direction is not None:
                    curr_grad = torch.autograd.grad(loss_bd, self.model.parameters(), retain_graph=True)


                total_loss = loss_task + self.alpha * loss_bd
                total_loss.backward()


                for p in self.model.parameters():
                    if p.grad is not None:
                        p.grad.data *= self.gamma 

                self.optimizer.step()

        with torch.no_grad():
            self.prev_update_direction = [(p - p_old).detach() for p, p_old in zip(self.model.parameters(), old_params)]


import copy
import torch
import torch.nn as nn
import numpy as np
import time
from flcore.clients.clientbase import Client
from flcore.attacks.ArmsRace import TriggerGenerator, feature_matching_loss, perception_loss

class clientArmsRace(Client):
    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)
        
        self.target_label = args.target_label  
        self.epsilon = args.trigger_epsilon    
        self.alpha = 0.5                       
        self.beta = 0.5                        
        
        self.generator = TriggerGenerator(input_channels=3).to(self.args.device)
        self.gen_optimizer = torch.optim.Adam(self.generator.parameters(), lr=0.01)
        
        self.prev_grad = None

    def train(self):
        trainloader = self.load_train_data()
        model = self.model
        model.train()
        self.generator.train()

        model_sim = copy.deepcopy(model)
        optimizer_sim = torch.optim.SGD(model_sim.parameters(), lr=self.learning_rate)
        
        for i, (x, y) in enumerate(trainloader):
            if i > 5: break 
            x, y = x.to(self.args.device), y.to(self.args.device)
            
            noise = self.generator(x) * self.epsilon
            poison_x = torch.clamp(x + noise, 0, 1)
            target_y = torch.full_like(y, self.target_label)

            self.gen_optimizer.zero_grad()
            
            clean_feats = model_sim(x) 
            poison_feats = model_sim(poison_x)
            
            loss_feat = feature_matching_loss(clean_feats, poison_feats) 
            loss_per = perception_loss(noise)                            
            
            loss_gen = loss_feat + 0.1 * loss_per
            loss_gen.backward()
            self.gen_optimizer.step()
        
        optimizer = torch.optim.SGD(model.parameters(), lr=self.learning_rate)
        
        for epoch in range(self.local_epochs):
            for i, (x, y) in enumerate(trainloader):
                x, y = x.to(self.args.device), y.to(self.args.device)
                
                with torch.no_grad():
                    noise = self.generator(x) * self.epsilon
                    poison_x = torch.clamp(x + noise, 0, 1)
                    target_y = torch.full_like(y, self.target_label)
                
                optimizer.zero_grad()
                
                output_clean = model(x)
                output_poison = model(poison_x)
                
                loss_clean = self.loss(output_clean, y)
                loss_backdoor = self.loss(output_poison, target_y)
                
                loss_fim = -torch.norm(loss_backdoor) 
                
                total_loss = loss_clean + loss_backdoor
                
                if self.prev_grad is not None:
                    pass 
                
                total_loss.backward()
                
                
                optimizer.step()

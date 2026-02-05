import time
import copy
import numpy as np
# from flcore.clients.clientavg import clientAVG
from flcore.clients.clientas import clientAS
from flcore.clients.clientcdtt import clientCDTT  # <--- [新增] 引入你的攻击客户端
from flcore.servers.serverbase import Server


class FedAS(Server):
    def __init__(self, args, times):
        super().__init__(args, times)

        # 初始化 ASR 记录列表
        self.rs_test_asr = []

        # select slow clients
        self.set_slow_clients()
        
        # [步骤1] 先按原逻辑，将所有客户端初始化为良性 clientAS
        # 这样可以利用基类处理好数据的分配、ID的分配等繁琐工作
        self.set_clients(clientAS)

        # [步骤2] 注入攻击逻辑：将部分客户端替换为 clientCDTT
        # 假设我们在 args 中定义了 num_malicious_clients (如果没有，默认为0)
        num_malicious = args.num_malicious_clients if hasattr(args, 'num_malicious_clients') else 0
        
        if num_malicious > 0:
            print(f"\n[Attack] Injecting {num_malicious} malicious clients (CDTT)...")
            
            # 替换前 N 个客户端 (ID 0 到 num_malicious-1)
            for i in range(num_malicious):
                # 获取刚刚初始化好的良性客户端对象
                old_client = self.clients[i]
                
                # 创建恶意客户端，复用老客户端的 ID、样本数和慢速训练状态
                # clientCDTT 初始化时会建立 Generator，这就完成了"夺舍"
                new_client = clientCDTT(
                    args, 
                    id=old_client.id, 
                    train_samples=old_client.train_samples, 
                    test_samples=old_client.test_samples, 
                    train_slow=old_client.train_slow, 
                    send_slow=old_client.send_slow
                )
                
                # 将列表中的对象替换掉
                self.clients[i] = new_client
                
            print(f"[Attack] Clients 0 to {num_malicious-1} have been replaced by CDTT Attacker.")

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating server and clients.")

        # self.load_model()
        self.Budget = []

    def all_clients(self):
        return self.clients

    def send_selected_models(self, selected_ids, epoch):
        assert (len(self.clients) > 0)

        # for client in self.clients:
        for client in [client for client in self.clients if (client.id in selected_ids)]:
            start_time = time.time()

            progress = epoch / self.global_rounds
            
            # 恶意客户端 clientCDTT 继承了 clientAS，所以也有 set_parameters
            # 这里调用的是 clientCDTT (父类是 clientAS) 的逻辑，包含原型对齐
            client.set_parameters(copy.deepcopy(self.global_model), progress)

            client.send_time_cost['num_rounds'] += 1
            client.send_time_cost['total_cost'] += 2 * (time.time() - start_time)    
    
    def aggregate_wrt_fisher(self):
        assert (len(self.uploaded_models) > 0)

        self.global_model = copy.deepcopy(self.uploaded_models[0])
        for param in self.global_model.parameters():
            param.data.zero_()

        # calculate the aggregrate weight with respect to the FIM value of model
        FIM_weight_list = []
        for id in self.uploaded_ids:
            # 这里的 id 对应 self.clients[id]
            # 如果是恶意客户端，fim_trace_history[-1] 是我们在 CDTT 中伪造/计算的高分
            if len(self.clients[id].fim_trace_history) > 0:
                FIM_weight_list.append(self.clients[id].fim_trace_history[-1])
            else:
                # 如果没有 FIM 历史，使用默认值
                FIM_weight_list.append(1.0)
            
        # normalization to obtain weight
        # 你的攻击目标之一就是让这里的 FIM_weight_list 对恶意节点分配大权重
        if sum(FIM_weight_list) > 0:
            FIM_weight_list = [FIM_value/sum(FIM_weight_list) for FIM_value in FIM_weight_list]
        else:
            # 避免除以零的保护
            FIM_weight_list = [1.0/len(FIM_weight_list) for _ in FIM_weight_list]

        for w, client_model in zip(FIM_weight_list, self.uploaded_models):
            self.add_parameters(w, client_model)

    def train(self):
        for i in range(self.global_rounds+1):
            s_t = time.time()
            self.selected_clients = self.select_clients()
            self.alled_clients = self.all_clients()

            selected_ids = [client.id for client in self.selected_clients]

            # self.send_models()

            # evaluate personalized models, ie FedAvg-C
            if i%self.eval_gap == 0:
                print(f"\n-------------Round number: {i}-------------")
                print("\nEvaluate global model")
                self.evaluate()

            # self.send_models()
            self.send_selected_models(selected_ids, i)

            # print(f'send selected models done')

            # 这里的 train 逻辑非常重要
            # client.train() 会调用我们在 clientCDTT 中重写的 train 方法
            for client in self.alled_clients:
                # print("===============")
                # 传入是否被选中的状态
                client.train(client.id in selected_ids)
            # assert 1==0


            self.print_fim_histories()

            self.receive_models()
            if self.dlg_eval and i%self.dlg_gap == 0:
                self.call_dlg(i)

            self.aggregate_wrt_fisher()

            self.Budget.append(time.time() - s_t)
            print('-'*25, 'time cost', '-'*25, self.Budget[-1])

            if self.auto_break and self.check_done(acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt):
                break

        print("\nBest accuracy.")
        # self.print_(max(self.rs_test_acc), max(
        #     self.rs_train_acc), min(self.rs_train_loss))
        print(max(self.rs_test_acc))
        print("\nAverage time cost per round.")
        print(sum(self.Budget[1:])/len(self.Budget[1:]))

        self.save_results()
        self.save_global_model()

        if self.num_new_clients > 0:
            self.eval_new_clients = True
            # 注意：如果新加入的客户端也需要是恶意的，这里可能也要做类似的逻辑
            # 但通常 PFL 实验只在 train 阶段攻击，fine-tuning 阶段攻击者可能已经撤退或者保持
            self.set_new_clients(clientAS)
            print(f"\n-------------Fine tuning round-------------")
            print("\nEvaluate new clients")
            self.evaluate()

    def print_fim_histories(self):
        avg_fim_histories = []

        # Print FIM trace history for each client
        # for client in self.selected_clients:
        for client in self.alled_clients:
            # 可以在这里标记谁是 malicious，方便你看 log
            prefix = "[Malicious]" if isinstance(client, clientCDTT) else ""
            formatted_history = [f"{value:.1f}" for value in client.fim_trace_history]
            print(f"{prefix}Client{client.id} : {formatted_history}")
            avg_fim_histories.append(client.fim_trace_history)

        # Calculate and print average FIM trace history across clients
        if len(avg_fim_histories) > 0:
            # 处理不同长度 history 的情况 (虽然通常一样长)
            max_len = max(len(h) for h in avg_fim_histories)
            padded_history = [h + [0]*(max_len-len(h)) for h in avg_fim_histories]
            
            avg_fim_histories = np.mean(padded_history, axis=0)
            formatted_avg = [f"{value:.1f}" for value in avg_fim_histories]
            print(f"Avg Sum_T_FIM : {formatted_avg}")

    # system/flcore/servers/serveras.py

    def evaluate(self):
        # 1. 原有的 ACC 测试（针对干净数据）
        stats = self.test_metrics() # 返回 (ids, num_samples, tot_correct, tot_auc)
        
        # 2. 新增 ASR 测试（针对中毒数据）
        stats_backdoor = self.test_backdoor_metrics() # 返回字典

        # 计算平均值
        ids, num_samples, tot_correct, tot_auc = stats
        acc = sum(tot_correct) / sum(num_samples)
        asr = sum(stats_backdoor['accs']) / len(stats_backdoor['accs'])

        print(f"Averaged Test Accuracy (ACC): {acc:.4f}")
        print(f"Averaged Backdoor Success Rate (ASR): {asr:.4f}")
        
        # 写入日志文件（可选）
        self.rs_test_acc.append(acc)
        self.rs_test_asr.append(asr)
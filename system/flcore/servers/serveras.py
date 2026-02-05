import time
import copy
import numpy as np
from flcore.clients.clientas import clientAS
from flcore.clients.clientarms import clientCDTT  
from flcore.servers.serverbase import Server


class FedAS(Server):
    def __init__(self, args, times):
        super().__init__(args, times)

        self.rs_test_asr = []

        # select slow clients
        self.set_slow_clients()
        
        self.set_clients(clientAS)

        num_malicious = args.num_malicious_clients if hasattr(args, 'num_malicious_clients') else 0
        
        if num_malicious > 0:
            print(f"\n[Attack] Injecting {num_malicious} malicious clients (CDTT)...")
            
            for i in range(num_malicious):
                old_client = self.clients[i]
                
                new_client = clientCDTT(
                    args, 
                    id=old_client.id, 
                    train_samples=old_client.train_samples, 
                    test_samples=old_client.test_samples, 
                    train_slow=old_client.train_slow, 
                    send_slow=old_client.send_slow
                )
                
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
            if len(self.clients[id].fim_trace_history) > 0:
                FIM_weight_list.append(self.clients[id].fim_trace_history[-1])
            else:
                FIM_weight_list.append(1.0)
            
        # normalization to obtain weight
        if sum(FIM_weight_list) > 0:
            FIM_weight_list = [FIM_value/sum(FIM_weight_list) for FIM_value in FIM_weight_list]
        else:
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

            for client in self.alled_clients:
                client.train(client.id in selected_ids)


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
            self.set_new_clients(clientAS)
            print(f"\n-------------Fine tuning round-------------")
            print("\nEvaluate new clients")
            self.evaluate()

    def print_fim_histories(self):
        avg_fim_histories = []

        # Print FIM trace history for each client
        # for client in self.selected_clients:
        for client in self.alled_clients:
            prefix = "[Malicious]" if isinstance(client, clientCDTT) else ""
            formatted_history = [f"{value:.1f}" for value in client.fim_trace_history]
            print(f"{prefix}Client{client.id} : {formatted_history}")
            avg_fim_histories.append(client.fim_trace_history)

        # Calculate and print average FIM trace history across clients
        if len(avg_fim_histories) > 0:
            max_len = max(len(h) for h in avg_fim_histories)
            padded_history = [h + [0]*(max_len-len(h)) for h in avg_fim_histories]
            
            avg_fim_histories = np.mean(padded_history, axis=0)
            formatted_avg = [f"{value:.1f}" for value in avg_fim_histories]
            print(f"Avg Sum_T_FIM : {formatted_avg}")


    def evaluate(self):
        stats = self.test_metrics() 
        
        stats_backdoor = self.test_backdoor_metrics()

        ids, num_samples, tot_correct, tot_auc = stats
        acc = sum(tot_correct) / sum(num_samples)
        asr = sum(stats_backdoor['accs']) / len(stats_backdoor['accs'])

        print(f"Averaged Test Accuracy (ACC): {acc:.4f}")
        print(f"Averaged Backdoor Success Rate (ASR): {asr:.4f}")
        
        self.rs_test_acc.append(acc)
        self.rs_test_asr.append(asr)
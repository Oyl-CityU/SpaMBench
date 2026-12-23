import numpy as np
import torch
import opt
from utils import post_proC, print_metrics, set_seed
from model import SpaMICS
from evaluation import eval
from load_data import load_data
import tqdm
import time as time
import os
import pandas as pd


if __name__ == '__main__':
    
    set_seed(seed=opt.args.seed)

    output_dir = "results/{}".format(opt.args.name)

    # Load data
    X_omics1, X_omics2, adj_feature_omics1, adj_feature_omics2, label, adj_spatial_omics1, adj_spatial_omics2 = load_data()

    opt.args.n_omics1 = X_omics1.shape[1]
    opt.args.n_omics2 = X_omics2.shape[1]

    if opt.args.name in ['08_Human_Breast_Cancer', "09_Human_skin"]:
        opt.args.n_cluster = 10
        label = None
    elif opt.args.name in ['11_Mouse_postnatal_brain_Slice3', "10_Mouse_Thymus1", "13_Mouse_postnatal_brain_Slice1"]:
        opt.args.n_cluster = 8
        label = None
    else:
        opt.args.n_cluster = len(np.unique(label))
        
    for run_id in range(10):
        # run_id = 9
        print(f"\n=================== Run {run_id+1}/{10} =================")
        start_time = time.time()

        print("=" * 10 + " Pretraining has begun! " + "=" * 10)
        print("=============Print clusters:{}=========".format(opt.args.n_cluster))

        model = SpaMICS(X_omics2.shape[0]).cuda(opt.args.device)
        optimizer0 = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=opt.args.pretrain_lr)
        pbar = tqdm.tqdm(range(31), ncols=200)

        for epoch in pbar:
            loss_rec = model(X_omics1, X_omics2, adj_feature_omics1, adj_feature_omics2, adj_spatial_omics1,
                            adj_spatial_omics2, stage=0)

            pretrain_loss = loss_rec
            optimizer0.zero_grad()
            pretrain_loss.backward()
            optimizer0.step()

            pbar.set_postfix({'loss': '{0:1.4f}'.format(pretrain_loss)})

        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=opt.args.pretrain_lr)
        pbar = tqdm.tqdm(range(opt.args.pretrain_epoch + 1), ncols=200)
        for epoch in pbar:
            loss_rec = model(X_omics1, X_omics2, adj_feature_omics1, adj_feature_omics2, adj_spatial_omics1,
                            adj_spatial_omics2, stage=1)

            pretrain_loss = loss_rec
            optimizer.zero_grad()
            pretrain_loss.backward()
            optimizer.step()

            pbar.set_postfix({'loss': '{0:1.4f}'.format(pretrain_loss)})

        optimizer2 = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=opt.args.train_lr)
        pbar2 = tqdm.tqdm(range(opt.args.epoch + 1), ncols=200)
        for epoch in pbar2:

            loss_rec, loss_self, loss_reg, loss_dis, S = model(X_omics1, X_omics2, adj_feature_omics1, adj_feature_omics2,
                                                            adj_spatial_omics1, adj_spatial_omics2, stage=2)

            total_loss = loss_rec + opt.args.lambda_1 * loss_self + opt.args.lambda_2 * loss_reg + opt.args.lambda_3 * loss_dis

            optimizer2.zero_grad()
            total_loss.backward()
            optimizer2.step()

            pbar2.set_postfix({'loss': '{0:1.4f}'.format(total_loss)})
            if epoch % 600 == 0 and epoch != 0:
                S_cpu = S.cpu().detach().numpy()
                pred, _ = post_proC(S_cpu, opt.args.n_cluster)

                if label is not None:
                    acc, f1, nmi, ari, ami, _, _ = eval(label, pred)
                    print_metrics(acc, f1, nmi, ari, ami)

        end_time = time.time()

        # 确保输出目录存在
        os.makedirs(os.path.join(output_dir, 'latent'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)

        # Save latent features
        latent_features = S_cpu
        print(latent_features.shape)
        np.save(os.path.join(output_dir, 'latent', f'latent_{run_id}.npy'), latent_features)

        # Save clustering results (using both mclust and KMeans for comparison)
        pre_label = pred
        print(pre_label.shape)
        np.save(os.path.join(output_dir, 'labels', f'labels_{run_id}.npy'), pre_label)

        # Record performance
        log_data = {
            "run_id": run_id,
            "runtime_seconds": end_time - start_time
        }
        pd.DataFrame([log_data]).to_csv(os.path.join(output_dir, f"log_{run_id}.csv"), index=False)

    logs = []
    for run_id in range(10):
        log_path = os.path.join(output_dir, f"log_{run_id}.csv")
        if os.path.exists(log_path):
            logs.append(pd.read_csv(log_path))
            
    if logs:
        pd.concat(logs).to_csv(os.path.join(output_dir, "summary_log.csv"), index=False)

    print(f"\nAll experiments completed. Results saved to: {output_dir}")


    for i in range(10):
        labels = np.load(os.path.join(output_dir, f'labels/labels_{i}.npy'), allow_pickle=True)
        print(len(np.unique(labels)))

    

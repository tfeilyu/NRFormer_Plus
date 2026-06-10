import torch
import numpy as np
import argparse,tqdm
import time,yaml,math
import pandas as pd
from src import utils
from src.trainer import Trainer
from src.model.NRFormer_Plus import PGRT2
from src.DataProcessing import RadiationDataProcessing,DataLoaderM
import os, sys, random
from pathlib import Path
import wandb, datetime
import warnings
warnings.filterwarnings('ignore')

# W&B is in offline mode for the sudden-change probe (no upload needed).
# Override with WANDB_MODE=online before running if you want a live dashboard.
os.environ.setdefault('WANDB_MODE', 'offline')
if os.environ['WANDB_MODE'].lower() not in ('disabled', 'offline'):
    wandb.login()

import warnings
warnings.filterwarnings('ignore')


def data_matrix_processing(data_matrix):
    data = []
    length = len(data_matrix)
    for i in range(length):
        if i % all_args['out_length'] == 0:
            data.append(data_matrix[i, :, :])
    matrix = torch.cat(data, dim=1)
    all_data = matrix.T

    return all_data


def save_data(matrix_y, matrix_pre, tag):
    # np.savetxt(save_test_folder+'/'+args.dataset+'_'+tag+'.csv', matrix.cpu().detach().numpy(), fmt='%.2f', delimiter=',')
    data_y = pd.DataFrame(matrix_y.cpu().detach().numpy())
    data_y.columns = ['{}-y'.format(a) for a in TFdata.nodeID.keys()]

    data_pre = pd.DataFrame(matrix_pre.cpu().detach().numpy())
    data_pre.columns =['{}-pre-{}'.format(a, args.model_name) for a in TFdata.nodeID.keys()]

    data_csv_temp = pd.concat([data_y, data_pre], axis=1)
    title = list(data_csv_temp.keys())
    title.sort()
    data_csv = data_csv_temp[title]

    original_data = TFdata.traffic_data[tag+'_data']

    data_time = original_data.iloc[all_args['out_length']:len(data_csv)+all_args['out_length'], 0]
    data_csv.insert(loc=0, column='time', value=data_time.tolist())

    data_pre.to_csv(save_test_folder+'/'+args.model_name+'_'+args.dataset+'_'+args.model_des+'_'+tag+'_yhat.csv', index=False)
    data_csv.to_csv(save_test_folder+'/'+args.model_name+'_'+args.dataset+'_'+args.model_des+'_'+tag+'_prediction.csv', index=False)
    original_data.to_csv(save_test_folder+'/'+args.model_name+'_'+args.dataset+'_'+args.model_des+'_'+tag+'_original.csv', index=False)

    print('prediction on [{} dataset] save successful \n'.format(tag))

def predict_model(tag):
    outputs = []
    true_y = []
    for iter, (x, y) in enumerate(dataloader['{}_loader'.format(tag)].get_iterator()):
        x = torch.Tensor(x).to(device).squeeze()

        y = torch.Tensor(y).to(device)
        y = y.transpose(1, 3)
        with torch.no_grad():
            prediction = engine.model(x)
        outputs.append(prediction.transpose(1, 2))
        true_y.append(y.squeeze(dim=1))
    yhat = torch.cat(outputs, dim=0)
    pred = scaler.inverse_transform(yhat)
    pred = torch.clamp(pred, min=scaler.min_value, max=scaler.max_value)
    true_y = torch.cat(true_y, dim=0)
    mae, mape, rmse = utils.metric(pred, true_y)

    logs = '{} MAE: {:.4f}, {} MAPE: {:.4f}, {} RMSE: {:.4f}'
    print(logs.format(tag, mae, tag, mape, tag, rmse))
    result_file.write(logs.format(tag, mae, tag, mape, tag, rmse)+'\n')

    single_pred = {}
    for i in range(all_args['num_sensors']):
        y_one = true_y[:, i:i + 1, ...].squeeze(dim=1)
        pred_one = pred[:, i:i + 1, ...].squeeze(dim=1)
        mae_one, mape_one, rmse_one = utils.metric(pred_one, y_one)
        k = [k for k, v in TFdata.nodeID.items() if v == i][0]
        single_pred[k] = mae_one

    single_pred = sorted(single_pred.items(), key=lambda x: x[1])
    single_pred_path = save_test_folder + '/{}_single_pred.txt'.format(tag)
    with open(single_pred_path, 'w') as f:
        for k, v in single_pred:
            f.write(str(k) + ': ' + str(v) + '\n')

    data_y = data_matrix_processing(true_y)
    data_pre = data_matrix_processing(pred)
    save_data(data_y, data_pre, tag)

def str2bool(value):
    """Parse common string forms of booleans for argparse."""
    if isinstance(value, bool):
        return value

    normalized = value.strip().lower()
    if normalized in {'true', 't', '1', 'yes', 'y'}:
        return True
    if normalized in {'false', 'f', '0', 'no', 'n'}:
        return False

    raise argparse.ArgumentTypeError(
        f"Invalid boolean value: {value!r}. Use one of true/false, yes/no, 1/0."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_ids', type=str, default='0', help='gpu ids: 0; use -1 for CPU')
    parser.add_argument('--dataset', type=str, default='1D-data', help='model dataset')
    parser.add_argument('--model_name', type=str, default='NRFormer_Plus', help='NRFormer, NRFormer_Plus')
    parser.add_argument('--batch_size', type=int, default=8, help='NRFormer, NRFormer_Plus')

    parser.add_argument('--use_RevIN', type=str2bool, default=True, help='NRFormer, NRFormer_Plus')

    parser.add_argument('--IsLocationEncoder', type=str2bool, default=True, help='NRFormer, NRFormer_Plus')
    parser.add_argument('--IsLocationInfo', type=str2bool, default=True, help='NRFormer, NRFormer_Plus')

    parser.add_argument('--Is_wind_angle', type=str2bool, default=True, help='NRFormer, NRFormer_Plus')
    parser.add_argument('--Is_wind_speed', type=str2bool, default=True, help='NRFormer, NRFormer_Plus')
    parser.add_argument('--Is_air_temperature', type=str2bool, default=True, help='NRFormer, NRFormer_Plus')
    parser.add_argument('--Is_dew_point', type=str2bool, default=True, help='NRFormer, NRFormer_Plus')

    parser.add_argument('--IsDayOfYearEmbedding', type=str2bool, default=False, help='NRFormer, NRFormer_Plus')

    parser.add_argument('--num_temporal_att_layer', type=int, default=4, help='NRFormer, NRFormer_Plus')
    parser.add_argument('--num_spatial_att_layer', type=int, default=2, help='NRFormer, NRFormer_Plus')

    parser.add_argument('--hidden_channels', type=int, default=32, help='hidden dimension')
    parser.add_argument('--end_channels', type=int, default=512, help='output projection dimension')
    parser.add_argument('--temporal_dropout', type=float, default=0.3, help='dropout in temporal self-attention')
    parser.add_argument('--ffn_ratio', type=int, default=1, help='FFN expansion ratio in temporal attention')
    parser.add_argument('--spatial_heads', type=int, default=8, help='number of attention heads in spatial module')

    parser.add_argument('--use_log_space', type=str2bool, default=True, help='Iter1: log-space modeling')
    parser.add_argument('--use_residual', type=str2bool, default=False, help='Iter1: residual prediction')
    parser.add_argument('--use_rain_gate', type=str2bool, default=True, help='Iter2: rain-aware gating')
    parser.add_argument('--scheduler', type=str, default='cosine', help='Iter2: multistep or cosine')
    parser.add_argument('--warmup_epochs', type=int, default=5, help='Iter2: warmup epochs for cosine scheduler')
    parser.add_argument('--weight_lr', type=float, default=0.001, help='learning rate (override yaml)')
    parser.add_argument('--num_global_nodes', type=int, default=0, help='Iter3: virtual global nodes for spatial attn')
    parser.add_argument('--fusion_type', type=str, default='2way', help='Iter5: 2way or 3way fusion')
    parser.add_argument('--spatial_swap', type=str2bool, default=True, help='Iter5: swap spatial Q/K and V')
    parser.add_argument('--horizon_weight', type=str, default='none', help='Iter5: none/linear/inverse_acf')
    parser.add_argument('--num_region_clusters', type=int, default=20,
                        help='Iter4: region-aware attention (0=disabled, 15-20 recommended)')
    parser.add_argument('--physics_type', type=str, default='diffusion', help='Iter5: diffusion or regional')
    parser.add_argument('--use_physics', type=str2bool, default=True, help='Iter7: enable/disable physics module')
    parser.add_argument('--simple_meteo', type=str2bool, default=False,
                        help='Iter7: use NRFormer-style simple meteo encoder')
    parser.add_argument('--spatial_v_source', type=str, default='rad', help='Iter7: rad or temporal_mlp for spatial V')
    parser.add_argument('--early_stop_steps', type=int, default=30, help='early stopping patience (override yaml)')
    parser.add_argument('--physics_mode', type=str, default='feature',
                        help='Iter8: feature/aux_loss/residual/light/horizon_adaptive')
    parser.add_argument('--physics_lambda', type=float, default=0.01, help='Iter8: weight for physics aux loss')

    parser.add_argument('--epochs', type=int, default=300, help='number of epochs to search')
    parser.add_argument('--run_times', type=int, default=1, help='number of run')
    parser.add_argument('--seed', type=int, default=2026, help='random seed override')
    parser.add_argument('--model_des', type=str, default='clean_ms_feat_tl4_s2026_20260330-231314', help='save model param')

    parser.add_argument('--sudden_change', type=bool, default=True, help='')

    args = parser.parse_args()

    with open(f'./model_settings/{args.model_name}.yaml', 'r') as config_filepath:
        hyperparams = yaml.load(config_filepath, Loader=yaml.FullLoader)
    model_args = hyperparams['model']
    data_args = hyperparams['data']
    trainer_args = hyperparams['trainer']

    trainer_args['gpu_count'] = torch.cuda.device_count() if torch.cuda.is_available() else 0
    trainer_args['gpu_info'] = torch.cuda.get_device_name()

    device = torch.device('cuda:{}'.format(args.gpu_ids[0])) if args.gpu_ids else torch.device('cpu')
    model_args['device'] = device

    all_args = {**vars(args), **model_args, **data_args, **trainer_args}

    # data processing
    TFdata = RadiationDataProcessing(all_args)
    scaler = TFdata.scaler
    dataloader = TFdata.dataloader
    mask_support_adj = [torch.tensor(i).to(device) for i in TFdata.adj_mx_01]

    loc_feature = torch.tensor(dataloader['loc_feature']).to(device)

    random.seed(all_args['seed'])
    np.random.seed(all_args['seed'])
    torch.manual_seed(all_args['seed'])
    torch.cuda.manual_seed(all_args['seed'])
    torch.cuda.manual_seed_all(all_args['seed'])

    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    if args.sudden_change:
        value_sameple_list = []
        test_samples = dataloader['x_test'].shape[0]
        x_value = scaler.inverse_transform(dataloader['x_test'])
        for i in range(test_samples):
            mean_y = dataloader['y_test'][i][:,:,0].mean(axis=1)
            mean_x = x_value[i][:, :, 0].mean(axis=1)
            max_value = mean_y.max()
            min_value = mean_x.min()
            v = max_value - min_value
            value_sameple_list.append(v)
        temp_list = value_sameple_list
        temp_list.sort(reverse=True)

        yuzhi = temp_list[int(test_samples*0.1)]
        indices = [index for index, value in enumerate(value_sameple_list) if value < yuzhi]

        sudden_change_x = np.delete(dataloader['x_test'], indices, axis=0)
        sudden_change_y = np.delete(dataloader['y_test'], indices, axis=0)

        dataloader['sudden_change_x'] = sudden_change_x
        dataloader['sudden_change_y'] = sudden_change_y
        dataloader['sudden_change_loader'] = DataLoaderM(sudden_change_x, sudden_change_y, all_args['batch_size'])

    cluster_ids = dataloader.get('cluster_ids', None)
    model = PGRT2(all_args, mask_support_adj, cluster_ids=cluster_ids)

    num_Params = sum([p.nelement() for p in model.parameters()])
    print('Number of model parameters is', num_Params)

    save_folder = './logs/' + args.model_name
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)
    save_model_path = os.path.join(save_folder, args.dataset +'/'+ str(args.model_des) + '/best_model.pt')

    engine = Trainer(model, all_args, scaler, device)
    try:
        best_epoch = engine.load(save_model_path)
        print('\nload architecture [best epoch {}] from {} [done] \n'.format(best_epoch, save_model_path))
    except Exception as e:
        print(e)
        print('load architecture [fail]')
        sys.exit()

    save_test_folder = './model_test/' + args.model_name + '/' + args.dataset + '/' + args.model_des
    if not os.path.exists(save_test_folder):
        os.makedirs(save_test_folder)
    result_path = save_test_folder + '/results.txt'
    result_file = open(result_path, 'w')

    if args.sudden_change:
        outputs = []
        true_test_y = []
        for iter, (x, y) in enumerate(dataloader['sudden_change_loader'].get_iterator()):
            test_x = torch.Tensor(x).to(device)
            test_x = test_x.transpose(1, 3)
            test_y = torch.Tensor(y).to(device)
            test_y = test_y.transpose(1, 3)[:, 0, :, :]

            with torch.no_grad():
                preds = engine.model(test_x, loc_feature)
                if isinstance(preds, tuple):
                    preds = preds[0]

            outputs.append(preds.squeeze(dim=1))
            true_test_y.append(test_y)
        test_yhat = torch.cat(outputs, dim=0)
        true_test_y = torch.cat(true_test_y, dim=0)
        # test_yhat = test_yhat[:test_y.size(0), ...]
        test_pred = scaler.inverse_transform(test_yhat)
        if all_args.get('use_log_space', False):
            test_pred = torch.expm1(test_pred)
        test_pred = torch.clamp(test_pred, min=0., max=scaler.max_value)
        test_mae, test_mape, test_rmse = utils.metric(test_pred, true_test_y)

        log = '{} Average Performance on Test Data - Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f} \n'
        print(log.format(all_args['out_length'], test_mae, test_mape, test_rmse))

        print('Single steps test:')
        mae = []
        mape = []
        rmse = []
        for i in [6,9,12,24]:
            i = i - 1
            pred_singlestep = test_pred[:, :, i]
            real = true_test_y[:, :, i]
            metrics_single = utils.metric(pred_singlestep, real)
            log = 'horizon {:d}, Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'
            print(log.format(i + 1, metrics_single[0], metrics_single[1], metrics_single[2]))
            mae.append(metrics_single[0])
            mape.append(metrics_single[1])
            rmse.append(metrics_single[2])

        print('\nAverage steps test:')
        mae_avg = []
        mape_avg = []
        rmse_avg = []
        for i in [6,9,12,24]:
            pred_avg_step = test_pred[:, :, :i]
            real = true_test_y[:, :, :i]
            metrics_avg = utils.metric(pred_avg_step, real)
            log = 'average {:d}, Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'
            print(log.format(i, metrics_avg[0], metrics_avg[1], metrics_avg[2]))
            mae_avg.append(metrics_avg[0])
            mape_avg.append(metrics_avg[1])
            rmse_avg.append(metrics_avg[2])

    else:
        data_pool = ['test']
        for name in data_pool:
            predict_model(name)

    print('Great, {} model test have done!'.format(args.model_des))


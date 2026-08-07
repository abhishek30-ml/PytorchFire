# @title Load the dataset
import numpy as np
import matplotlib.pyplot as plt
import os
import pickle
import argparse
from pytorchfire import WildfireModel, ManageFirebreak
from tqdm import tqdm
import torch
from matplotlib.animation import FuncAnimation
from IPython.display import HTML


def parse_arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument("--cx", 
                        type=float,
                        nargs=2,
                        metavar=("LOW", "HIGH"),
                        default = (220, 380),
                        help='Bounds for cx') # (250,350)
    
    parser.add_argument("--cy", 
                        type=float,
                        nargs=2,
                        metavar=("LOW", "HIGH"),
                        default = (300, 500),
                        help='Bounds for cy') # (320,420)
    
    parser.add_argument("--angle", 
                        type=float,
                        nargs=2,
                        metavar=("LOW", "HIGH"),
                        default = (0, 180),
                        help='Bounds for angle') # (0,180)
    
    parser.add_argument("--points",
                        type=int,
                        required=True,
                        help='No of points to sample in each dimension')
    
    parser.add_argument("--break_times", 
                        type=float,
                        nargs=2,
                        metavar=("time1", "time2"),
                        default = (40, 70),
                        help='Time at which firebreak is placed')

    return parser.parse_args()

def load_np_file(file_name):

    if os.path.exists(f'{file_name}.npy'):
        return np.load(f'{file_name}.npy')
    elif os.path.exists(f'{file_name}.npz'):
        ds = np.load(f'{file_name}.npz')
        if len(ds.files) == 1:
            return ds[ds.files[0]]
        else:
            raise ValueError(f"Multiple arrays found in {file_name}. Please provide a single array.")


def get_model(device):
    p_veg = load_np_file('examples/Bear_2020/p_veg')
    p_den = load_np_file('examples/Bear_2020/p_den')
    wind_towards_direction = load_np_file('examples/Bear_2020/wind_towards_direction')
    wind_velocity = load_np_file('examples/Bear_2020/wind_velocity')
    slope = load_np_file('examples/Bear_2020/slope')
    initial_ignition = load_np_file('examples/Bear_2020/initial_ignition')

    a = 0.13324953615665436 # @param {type:"number"}
    c_1 = 0.11270108073949814 # @param {type:"number"}
    c_2 = 0.15624772012233734 # @param {type:"number"}
    p_continue = 0.2814338207244873 # @param {type:"slider", min:0, max:1, step:0.05}
    p_h = 0.3236876130104065 # @param {type:"slider", min:0, max:1, step:0.05}

    model = WildfireModel({
            'p_veg': torch.tensor(p_veg),
            'p_den': torch.tensor(p_den),
            'wind_towards_direction': torch.tensor(wind_towards_direction[0]),
            'wind_velocity': torch.tensor(wind_velocity[0]),
            'slope': torch.tensor(slope),
            'initial_ignition': torch.tensor(initial_ignition, dtype=torch.bool)
        }, {
            'a': torch.tensor(a),
            'p_h': torch.tensor(p_h),
            'p_continue': torch.tensor(p_continue),
            'c_1': torch.tensor(c_1),
            'c_2': torch.tensor(c_2),
        })
    model.to(device)
    model.train()

    for p in model.parameters():
        p.requires_grad = False
    
    H = p_veg.shape[0]
    W = p_veg.shape[1]
    return model, H, W

def get_params(sample, break_times):
    params = {}
    for i, times in enumerate(break_times):
        
        params[times] = {
            'cx': torch.tensor(sample[3*i]),
            'cy': torch.tensor(sample[3*i + 1]),
            'angle': torch.tensor(sample[3*i + 2]),
            'length': torch.tensor(30.0),
            'width': torch.tensor(3.0),
            'efficiency': torch.tensor(1.0),
            'decay': torch.tensor(0.05)
        }
    return params

def get_loss2(H, W, model, params, device, max_steps, wind_step_interval, power=1, ensemble=10, seed=42):
    '''
    Run simulation once for max_steps with given parameters
    average_loss: sum of loss from [t1 to T, t2 to T, ... tn to T] avereaged over epochs
    Gives weighted loss
    '''
    average_loss = torch.zeros(len(params), dtype=torch.float, device=device) # for each timestep
    wind_towards_direction = load_np_file('examples/Bear_2020/wind_towards_direction')
    wind_velocity = load_np_file('examples/Bear_2020/wind_velocity')

    time_breaks = torch.tensor(np.array(list(params.keys())), device=device)

    firebreak = ManageFirebreak(H, W, device)
    for m in params.keys():
        firebreak.add_break(params[m])

    for e in range(ensemble):
        model.reset(seed = seed+e)
        firebreak.reset()
        break_counter = 0
        initial_loss = torch.tensor(0, dtype=torch.float, device=device)
        #loss = torch.zeros(len(params), dtype=torch.float, device=device)
        action_loss = torch.zeros(len(params), dtype=torch.float, device=device) 
        initial_loss = torch.zeros(len(params), dtype=torch.float, device=device) 

        for steps in range(max_steps):

            if steps % wind_step_interval == 0:
                model.wind_towards_direction = torch.tensor(
                    wind_towards_direction[steps // wind_step_interval], device=device)
                model.wind_velocity = torch.tensor(wind_velocity[steps // wind_step_interval],
                                                        device=device)
            
            if steps in params.keys():
                initial_loss[break_counter] = model.accumulator.sum()
                break_counter += 1
            model.compute(firebreak, break_counter)

            action_loss += (time_breaks <= steps).float() * model.accumulator.sum()

        
        for k in range(len(params)):
            action_loss[k] = action_loss[k]/(max_steps - time_breaks[k]) - initial_loss[k]
        average_loss += action_loss.pow(power)
        
    return (average_loss/ensemble).pow(1.0/power)

def run_all(H, W, points, model, cx_list, cy_list, angles, max_steps, wind_step_interval, device):
    loss_list = np.zeros((points, points, 10))
    params = {}

    for i, cx in enumerate(cx_list):
        for j, cy in enumerate(cy_list):
            for k, angle in enumerate(angles):
                params[40] = {'cx': torch.tensor(283.33/H),
                              'cy': torch.tensor(386.66/W),
                              'angle': torch.tensor(162/180.0),
                              'length': torch.tensor(30.0),
                              'width': torch.tensor(3.0),
                              'efficiency': torch.tensor(1.0),
                              'decay': torch.tensor(0.05)}
                
                params[70] = {'cx': torch.tensor(cx/H),
                              'cy': torch.tensor(cy/W),
                              'angle': torch.tensor(angle/180.0),
                              'length': torch.tensor(30.0),
                              'width': torch.tensor(3.0),
                              'efficiency': torch.tensor(1.0),
                              'decay': torch.tensor(0.05)}
                
                loss = get_loss2(model, params, device, max_steps, wind_step_interval, power=4, ensemble=10, seed=42)
                loss_list[i,j,k] = loss[1].item()
    
    return loss_list

def greedy_optimize(H, W, model, bounds, action_step, break_times, max_steps, wind_step_interval, device, epochs=5, step_size=0.05, jump_prob=0.3):
    """
    bounds: list of (low, high) for each dimension
    epochs: number of greedy iterations
    step_size: fraction of range to move per step
    """

    D = len(bounds)
    all_losses = []
    action_space = {'action':[],
                    'loss':[]
                    }

    for _ in range(epochs):

        improved = True
        # random initial point
        x = np.array([np.random.uniform(low, high) for (low, high) in bounds]) #Actions to optimize
        global_best_x = x.copy()
        params = get_params(x, break_times)

        best_loss = get_loss2(model, params, device, max_steps, wind_step_interval, power=4, ensemble=10, seed=42)[action_step]

        while improved:
            improved = False

            for i in range(D):
                low, high = bounds[i]
                span = high - low

                # try moving left and right
                candidates = [
                    np.clip(x[i] - step_size * span, low, high),
                    np.clip(x[i] + step_size * span, low, high)
                ]

                for c in candidates:
                    x_new = x.copy()
                    x_new[i] = c
                    params = get_params(x_new, break_times)

                    loss_new = get_loss2(model, params, device, max_steps, wind_step_interval, power=4, ensemble=10, seed=42)[action_step]
                    all_losses.append(loss_new)

                    if loss_new < best_loss:
                        x = x_new
                        best_loss = loss_new
                        improved = True
                        global_best_x = x.copy()

            # if no improvement in this full pass → random jump
            if not improved:
                action_space['action'].append(global_best_x)
                action_space['loss'].append(best_loss)

    return action_space, all_losses



def main():
    args = parse_arguments()

    max_steps = 100 # @param {type:"integer"}
    wind_step_interval = 15 # @param {type:"integer"}
    

    cx_bounds = tuple(args.cx)
    cy_bounds = tuple(args.cy)
    angle_bounds = tuple(args.angle)
    break_times = tuple(args.break_times)

    bounds = [cx_bounds, cy_bounds, angle_bounds]

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(device)
    model, H, W = get_model(device)

    loss_list = run_all(H, W, args.points, model, cx_list, cy_list, angles, max_steps, wind_step_interval, device)

    np.save('save_results/sampling_points/cx_loss2.npy', cx_list)
    np.save('save_results/sampling_points/cy_loss2.npy', cy_list)
    np.save('save_results/sampling_points/angles_loss2.npy', angles)
    np.save('save_results/sampling_points/losses_loss2.npy', loss_list)


if __name__ == '__main__':
    main()
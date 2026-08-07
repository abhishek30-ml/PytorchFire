import numpy as np
import matplotlib.pyplot as plt
import os
import torch
from pytorchfire import WildfireModel, ManageFirebreak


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

    initial_ignition[400,300] = True
    initial_ignition[401,300] = True
    initial_ignition[400,301] = True
    initial_ignition[399,300] = True
    initial_ignition[400,299] = True

    initial_ignition[401,301] = True
    initial_ignition[401,299] = True
    initial_ignition[399,301] = True
    initial_ignition[399,299] = True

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
            'length': torch.tensor(50.0),
            'width': torch.tensor(10.0),
            'efficiency': torch.tensor(1.0),
            'decay': torch.tensor(0.02)
        }
    return params

def run_simulation(model, firebreak, params, device, max_steps, wind_step_interval, seed):
    '''
    Run simulation once for max_steps with given parameters
    '''

    #model.to(device)
    #model.train()
    wind_towards_direction = load_np_file('examples/Bear_2020/wind_towards_direction')
    wind_velocity = load_np_file('examples/Bear_2020/wind_velocity')

    model.reset(seed = seed)
    firebreak.reset()
    
    postfix = {}
    output_list = []
    firebreak_list = []
    action_step = 0

    for steps in range(max_steps):
        postfix['steps'] = f'{steps + 1}/{max_steps}'

        if steps % wind_step_interval == 0:
            model.wind_towards_direction = torch.tensor(
                wind_towards_direction[steps // wind_step_interval], device=device)
            model.wind_velocity = torch.tensor(wind_velocity[steps // wind_step_interval],
                                                    device=device)
        if steps in params.keys():
            action_step += 1

        fb = firebreak.get_break(action_step)
        model.compute(fb)
        firebreak.break_counter[(fb > 0)] += 1

        outputs = model.state[0] | model.state[1]

        postfix['burned'] = model.state[1].sum().detach().cpu().item()

        output_list.append(outputs.cpu().detach().numpy())
        firebreak_list.append(firebreak.get_break(action_step).cpu().detach().numpy())


    return output_list, firebreak_list, postfix['burned']
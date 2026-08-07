# @title Load the dataset
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
from pytorchfire import WildfireModel, ManageFirebreak
from gausian_animate_traj import animate_traj
from matplotlib.animation import FuncAnimation
from IPython.display import HTML
import torch
import time
import json

def parse_arguments():

    parser = argparse.ArgumentParser()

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

def create_gif(output_list, firebreak_list, initial_break_list, save=None):
    fig, ax = plt.subplots()

    im = ax.imshow(output_list[0], cmap='hot')

    fb_rgba = np.zeros((*firebreak_list[0].shape, 4))
    #fb_rgba[ fb[1].cpu() != 0] = [1,1,1,1]
    fb_rgba[..., :3] = 1
    fb_rgba[..., 3] = firebreak_list[0]
    im_breaks = ax.imshow(fb_rgba)

    if initial_break_list is not None:
        initial_fb_rgba = np.zeros((*initial_break_list[0].shape, 4))
        initial_fb_rgba[..., 0] = 1
        initial_fb_rgba[..., 3] = initial_break_list[0]
        im_initial_break = ax.imshow(initial_fb_rgba)
    

    def update(frame):
        im.set_array(output_list[frame])

        fb_rgba[..., 3] = firebreak_list[frame]
        im_breaks.set_array(fb_rgba)

        if initial_break_list is not None:
            initial_fb_rgba[..., 3] = initial_break_list[frame]
            im_initial_break.set_array(initial_fb_rgba)
            return [im, im_breaks, im_initial_break]

        
        return [im, im_breaks]

    ani = FuncAnimation(
        fig, update, frames=len(output_list), interval=100, blit=True
    )
    if save != None:
        ani.save(save, fps=10)
    
    return HTML(ani.to_jshtml())

def no_break_gif(H, W, model, run_dir, max_steps, wind_step_interval, n_samples, device):

    params = get_params([], [])
    firebreak = ManageFirebreak(H, W, device)

    output_list, firebreak_list, total_burned = run_simulation(model, firebreak, params, device, max_steps, wind_step_interval, seed=42+0)

    total_burned_list = [total_burned]

    ensemble = np.array(output_list).astype(float)

    e_size = n_samples
    for i in range(1, e_size):
        output_list, firebreak_list, total_burned = run_simulation(model, firebreak, params, device, max_steps, wind_step_interval, seed=42+i)
        ensemble = ensemble + np.array(output_list).astype(float)
        total_burned_list.append(total_burned)

    ensemble = ensemble/(e_size)
    total_burned_list = np.array(total_burned_list)
    plot_burned_area(total_burned_list, run_dir, 'nobreak')

    ani = create_gif(ensemble, firebreak_list, initial_break_list=None, save=f'{run_dir}/nobreak.gif') #save='save_results/multibreaks/differentiable.gif'

    return total_burned_list


def plot_burned_area(total_burned_list, run_dir, btype):

    plt.figure()
    plt.hist(total_burned_list, bins=20)
    plt.axvline(total_burned_list.mean(), color='red', linestyle='--', label=f'mean={total_burned_list.mean():.2f}')
    plt.axvline(np.median(total_burned_list), color='green', linestyle='--', label=f'median={np.median(total_burned_list):.2f}')
    plt.legend()
    plt.xlabel('Total burned area')
    plt.savefig(f'{run_dir}/burned_{btype}.png')


def get_params(sample, break_times, length=50.0, width=10.0, decay=0.02):
    params = {}
    for i, times in enumerate(break_times):
        
        params[times] = {
            'cx': torch.tensor(sample[3*i]),
            'cy': torch.tensor(sample[3*i + 1]),
            'angle': torch.tensor(sample[3*i + 2]),
            'length': torch.tensor(length),
            'width': torch.tensor(width),
            'efficiency': torch.tensor(1.0),
            'decay': torch.tensor(decay)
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
        _ = model.compute(fb)
        firebreak.break_counter[(fb > 0)] += 1

        outputs = model.state[0] | model.state[1]

        postfix['burned'] = model.state[1].sum().detach().cpu().item()

        output_list.append(outputs.cpu().detach().numpy())
        firebreak_list.append(firebreak.get_break(action_step).cpu().detach().numpy())


    return output_list, firebreak_list, postfix['burned']


def get_loss2(model, firebreak, params, device, max_steps, wind_step_interval, 
              power=1, ensemble=10, seed=42, cx_offset=0, cy_offset=0, angle_offset=0, no_break_burnt=0.0):
    '''
    Run simulation once for max_steps with given parameters
    average_loss: sum of loss from [t1 to T, t2 to T, ... tn to T] avereaged over epochs
    Gives weighted loss
    '''
    average_loss = torch.zeros(len(params), dtype=torch.float, device=device) # for each timestep
    wind_towards_direction = load_np_file('examples/Bear_2020/wind_towards_direction')
    wind_velocity = load_np_file('examples/Bear_2020/wind_velocity')

    time_breaks = torch.tensor(np.array(list(params.keys())), device=device)

    for e in range(ensemble):
        model.reset(seed = seed+e)
        firebreak.reset()
        break_counter = 0
        initial_loss = torch.tensor(0, dtype=torch.float, device=device)
        action_loss = []
        initial_loss = torch.zeros(len(params), dtype=torch.float, device=device) 
    
        for steps in range(max_steps):
    
            if steps % wind_step_interval == 0:
                model.wind_towards_direction = torch.tensor(
                    wind_towards_direction[steps // wind_step_interval], device=device)
                model.wind_velocity = torch.tensor(wind_velocity[steps // wind_step_interval],
                                                        device=device)
                
            if steps in params.keys():
                initial_loss[break_counter] = model.accumulator.sum()  #[0-t1, 0-t2...]
                break_counter += 1
                
            # Get the break
            fb = firebreak.get_break(break_counter, offset_loc=len(params), cx_offset=cx_offset, cy_offset=cy_offset, angle_offset=angle_offset)
            _ = model.compute(fb, attach=True)
            firebreak.break_counter[(fb > 0)] += 1
    
            action_loss.append((time_breaks <= steps).float() * model.accumulator.sum())
            
    
        action_loss = torch.stack(action_loss).sum(dim=0)
        burned = model.state[1].sum().detach().cpu().item()
    
        action_loss = action_loss/(max_steps - time_breaks) - initial_loss
        #action_loss = action_loss * torch.exp(torch.tensor(1 -  (burned/no_break_burnt)**20 ) )
        average_loss += action_loss.pow(power)

        final_loss = (average_loss/ensemble).pow(1.0/power)
            
    return final_loss, burned

def get_loss2_box(model, firebreak, params, device, max_steps, wind_step_interval, 
              power=1, ensemble=10, seed=42, cx_offset=0, cy_offset=0, angle_offset=0, no_break_burnt=0.0):
    '''
    Run simulation once for max_steps with given parameters
    average_loss: sum of loss from [t1 to T, t2 to T, ... tn to T] avereaged over epochs
    Gives weighted loss
    '''
    average_loss = torch.zeros(len(params), dtype=torch.float, device=device) # for each timestep
    wind_towards_direction = load_np_file('examples/Bear_2020/wind_towards_direction')
    wind_velocity = load_np_file('examples/Bear_2020/wind_velocity')

    time_breaks = torch.tensor(np.array(list(params.keys())), device=device)

    for e in range(ensemble):
        model.reset(seed = seed+e)
        firebreak.reset()
        break_counter = 0
        initial_loss = torch.tensor(0, dtype=torch.float, device=device)
        action_loss = []
        initial_loss = torch.zeros(len(params), dtype=torch.float, device=device) 
    
        for steps in range(max_steps):
    
            if steps % wind_step_interval == 0:
                model.wind_towards_direction = torch.tensor(
                    wind_towards_direction[steps // wind_step_interval], device=device)
                model.wind_velocity = torch.tensor(wind_velocity[steps // wind_step_interval],
                                                        device=device)
                
            if steps in params.keys():
                initial_loss[break_counter] = model.accumulator.sum()  #[0-t1, 0-t2...]
                break_counter += 1
                
            # Get the break
            fb = firebreak.get_break(break_counter, offset_loc=len(params), cx_offset=cx_offset, cy_offset=cy_offset, angle_offset=angle_offset)
            _ = model.compute(fb, attach=True)
            firebreak.break_counter[(fb > 0)] += 1
    
            action_loss.append((time_breaks <= steps).float() * model.accumulator[fb>0].sum())
            
    
        action_loss = torch.stack(action_loss).sum(dim=0)
        burned = model.state[1].sum().detach().cpu().item()
    
        action_loss = action_loss/(max_steps - time_breaks)
        #action_loss = action_loss * torch.exp(torch.tensor(1 -  (burned/no_break_burnt)**20 ) )
        average_loss += action_loss.pow(power)

        final_loss = (average_loss/ensemble).pow(1.0/power)
            
    return final_loss, burned

def get_loss_new3(model, firebreak, params, device, max_steps, wind_step_interval, 
              power=1, ensemble=10, seed=42, cx_offset=0, cy_offset=0, angle_offset=0):
    '''
    Run simulation once for max_steps with given parameters
    average_loss: sum of loss from [t1 to T, t2 to T, ... tn to T] avereaged over epochs
    Gives weighted loss
    '''
    average_loss = torch.zeros(len(params), dtype=torch.float, device=device) # for each timestep
    wind_towards_direction = load_np_file('examples/Bear_2020/wind_towards_direction')
    wind_velocity = load_np_file('examples/Bear_2020/wind_velocity')

    time_breaks = torch.tensor(np.array(list(params.keys())), device=device)

    for e in range(ensemble):
        model.reset(seed = seed+e)
        firebreak.reset()
        break_counter = 0
        action_loss = []
        gamma_loss = torch.linspace(0, 1, max_steps, dtype = torch.float, device=device)
    
        for steps in range(max_steps):
    
            if steps % wind_step_interval == 0:
                model.wind_towards_direction = torch.tensor(
                    wind_towards_direction[steps // wind_step_interval], device=device)
                model.wind_velocity = torch.tensor(wind_velocity[steps // wind_step_interval],
                                                        device=device)
                
            if steps in params.keys():
                break_counter += 1
                
            # Get the break
            fb = firebreak.get_break(break_counter, offset_loc=len(params), cx_offset=cx_offset, cy_offset=cy_offset, angle_offset=angle_offset)
            ignite = model.compute(fb, attach=False)
            firebreak.break_counter[(fb > 0)] += 1
    
            action_loss.append((time_breaks <= steps).float() * ignite.sum() * gamma_loss[steps])
            
    
        action_loss = torch.stack(action_loss).sum(dim=0)
        burned = model.state[1].sum().detach().cpu().item()
    
        average_loss += action_loss.pow(power)

        final_loss = (average_loss/ensemble).pow(1.0/power)
            
    return final_loss, burned

def monte_carlo_gaussian_loss(model, firebreak, params, device, action_step, max_steps, wind_step_interval,
                              sigma_xyz, n_samples=16, power=4, ensemble=10, seed=42, random_model=False, no_break_burnt_list=0):

    sigma_xyz = torch.as_tensor(sigma_xyz, device=device, dtype=torch.float32)

    losses = []
    all_burned = []

    # Only sample half, then add the opposite points
    n_half = n_samples // 2
    g = torch.Generator(device=device)
    g.manual_seed(42)

    for k in range(n_half):
        if random_model:
            add_seed_pos = 2*k
            add_seed_neg = 2*k+1
        else:
            add_seed_pos = 0
            add_seed_neg = 0

        # Gaussian perturbation
        offset = torch.randn( 3, device=device, dtype=torch.float32, generator=g) * sigma_xyz

        # Positive perturbation
        loss_pos, burned_pos = get_loss2(model, firebreak, params, device, max_steps, wind_step_interval, 
                            power=power, ensemble=ensemble, seed=seed+add_seed_pos, 
                            cx_offset=offset[0], cy_offset=offset[1], angle_offset=offset[2], no_break_burnt=no_break_burnt_list[add_seed_pos])


        # Negative perturbation
        loss_neg, burned_neg = get_loss2(model, firebreak, params, device, max_steps, wind_step_interval,
                            power=power, ensemble=ensemble, seed=seed+add_seed_neg, 
                            cx_offset=-offset[0], cy_offset=-offset[1], angle_offset=-offset[2], no_break_burnt=no_break_burnt_list[add_seed_neg])


        losses.append(loss_pos[action_step])
        losses.append(loss_neg[action_step])
        all_burned.append(burned_pos)
        all_burned.append(burned_neg)

    losses = torch.stack(losses)
    all_burned = np.array(all_burned)

    return losses.pow(power).mean().pow(1.0/power), all_burned.mean()

def monte_carlo_gaussian_loss_box(model, firebreak, params, device, action_step, max_steps, wind_step_interval,
                              sigma_xyz, n_samples=16, power=4, ensemble=10, seed=42, random_model=False, no_break_burnt_list=0):

    sigma_xyz = torch.as_tensor(sigma_xyz, device=device, dtype=torch.float32)

    losses = []
    all_burned = []

    # Only sample half, then add the opposite points
    n_half = n_samples // 2
    g = torch.Generator(device=device)
    g.manual_seed(42)

    for k in range(n_half):
        if random_model:
            add_seed_pos = 2*k
            add_seed_neg = 2*k+1
        else:
            add_seed_pos = 0
            add_seed_neg = 0

        # Gaussian perturbation
        offset = torch.randn( 3, device=device, dtype=torch.float32, generator=g) * sigma_xyz

        # Positive perturbation
        loss_pos, burned_pos = get_loss2_box(model, firebreak, params, device, max_steps, wind_step_interval, 
                            power=power, ensemble=ensemble, seed=seed+add_seed_pos, 
                            cx_offset=offset[0], cy_offset=offset[1], angle_offset=offset[2], no_break_burnt=no_break_burnt_list[add_seed_pos])


        # Negative perturbation
        loss_neg, burned_neg = get_loss2_box(model, firebreak, params, device, max_steps, wind_step_interval,
                            power=power, ensemble=ensemble, seed=seed+add_seed_neg, 
                            cx_offset=-offset[0], cy_offset=-offset[1], angle_offset=-offset[2], no_break_burnt=no_break_burnt_list[add_seed_neg])


        losses.append(loss_pos[action_step])
        losses.append(loss_neg[action_step])
        all_burned.append(burned_pos)
        all_burned.append(burned_neg)

    losses = torch.stack(losses)
    all_burned = np.array(all_burned)

    return losses.pow(power).mean().pow(1.0/power), all_burned.mean()


def train_loop_adaptive_sigma(H, W, model, firebreak, params, action_step, n_samples, random_model, epochs, lrate, ensemble, power, sigma_xyz, have_scheduler, max_steps, wind_step_interval, no_break_burnt_list, device):
    '''
    sigma_xyz = [[20,20,30], [10,10,15], [2,2,5]]
    '''
    all_losses = []
    all_losses_no_sigma = []
    all_losses_local = []

    all_burned = []
    all_points = []

    for t in range(len(sigma_xyz)):
        print(f"Sigma: {sigma_xyz[t]}")
        optimizer = torch.optim.Adagrad([
            {"params": [firebreak.breaks[action_step].cx], "lr":lrate[0]},
            {"params": [firebreak.breaks[action_step].cy], "lr":lrate[1]},
            {"params": [firebreak.breaks[action_step].angle], "lr":lrate[2]},

        ])
        if have_scheduler:
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=epochs[t]//3, gamma=0.8)
        for epoch in range(epochs[t]):

            loss, burned = monte_carlo_gaussian_loss(model, firebreak, params, device, action_step, max_steps, wind_step_interval,
                                            sigma_xyz=sigma_xyz[t], n_samples=n_samples, power=power, 
                                            ensemble=ensemble, seed=42, random_model=random_model, no_break_burnt_list=no_break_burnt_list)

            loss.backward()
            # No sigma Loss
            loss_no_sigma, _ = monte_carlo_gaussian_loss(model, firebreak, params, device, action_step, max_steps, wind_step_interval,
                                                        sigma_xyz=[0.0,0.0,0.0], n_samples=n_samples, power=power, 
                                                        ensemble=ensemble, seed=42, random_model=random_model, no_break_burnt_list=no_break_burnt_list)
            loss_no_sigma = loss_no_sigma.item()

            # Local loss
            loss_local, _ = monte_carlo_gaussian_loss_box(model, firebreak, params, device, action_step, max_steps, wind_step_interval,
                                            sigma_xyz=sigma_xyz[t], n_samples=n_samples, power=power, 
                                            ensemble=ensemble, seed=42, random_model=random_model, no_break_burnt_list=no_break_burnt_list)
            loss_local = loss_local.item()

            optimizer.step()
            if have_scheduler:
                scheduler.step()
            optimizer.zero_grad()

            all_losses.append(loss.item())

            all_losses_no_sigma.append(loss_no_sigma)
            all_losses_local.append(loss_local)

            all_burned.append(burned)
            all_points.append(np.array([p.item() for p in firebreak.parameters() if p.requires_grad]) * np.array([H,W,180]))

            with torch.no_grad():
                for fb in firebreak.breaks:
                    fb.cx.clamp_(min=0.001, max=1.0-0.001)
                    fb.cy.clamp_(min=0.001, max=1.0-0.001)
    
    return all_losses, all_points, all_burned, all_losses_no_sigma, all_losses_local


def get_ensemble(H, W, model, x, break_times, all_points, max_steps, wind_step_interval, length, width, decay, n_samples, device):

    x_new = np.concatenate( [ x[:-3], np.array([float(all_points[-1][0]/H), float(all_points[-1][1]/W), float(all_points[-1][2]/180)]) ] )
    params = get_params(x_new, break_times, length, width, decay)
    firebreak = ManageFirebreak(H, W, device)

    for k in params.keys():
        firebreak.add_break(params[k])

    output_list, firebreak_list, total_burned = run_simulation(model, firebreak, params, device, max_steps, wind_step_interval, seed=42+0)
    total_burned_list = [total_burned]

    ensemble = np.array(output_list).astype(float)
    e_size = n_samples
    for i in range(1, e_size):
        output_list, firebreak_list, total_burned = run_simulation(model, firebreak, params, device, max_steps, wind_step_interval, seed=42+i)
        ensemble = ensemble + np.array(output_list).astype(float)
        total_burned_list.append(total_burned)

    ensemble = ensemble/(e_size)
    total_burned_list = np.array(total_burned_list)

    return ensemble, firebreak_list, total_burned_list


def plot_trajectory(H, W, ensemble, all_points, break_times, x, run_dir):
    plt.figure(figsize=(10,10))
    plt.imshow(ensemble[break_times[-1]])

    xs = np.array(all_points)[:,0]
    ys = np.array(all_points)[:,1]

    xs = np.insert(xs, 0, x[-3]*H)
    ys = np.insert(ys, 0, x[-2]*W)

    colors = np.linspace(0, 1, len(xs))
    plt.plot(ys, xs, color='gray', alpha=0.4)
    plt.scatter(ys, xs, c=colors, cmap='gray', s=40)
    plt.colorbar(label="Sequential index (gradient)", shrink=0.6)

    plt.xlim(200, 500)
    plt.ylim(500, 200)
    plt.tight_layout()

    plt.savefig(f'{run_dir}/trajectory.png')
    plt.close()

def plot_loss(losses_list, all_points, run_dir):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    axes = axes.ravel()
    axes[0].plot(losses_list)
    axes[0].set_title('Loss')
    axes[0].grid(True)

    axes[1].plot(np.array(all_points)[:,2])
    axes[1].set_title('Angle')
    axes[1].grid(True)

    axes[2].plot(np.array(all_points)[:,0])
    axes[2].set_title('X (top to bottom)')
    axes[2].grid(True)

    axes[3].plot(np.array(all_points)[:,1])
    axes[3].set_title('Y (left to right)')
    axes[3].grid(True)

    plt.savefig(f"{run_dir}/loss.png")
    plt.close()

def plot_loss_no_sigma(losses_list, losses_list_no_sigma, run_dir):
    plt.figure()
    plt.plot(losses_list, label='loss with sigma decay')
    plt.plot(losses_list_no_sigma, label='loss with no sigma')
    plt.grid()
    plt.legend()
    plt.savefig(f"{run_dir}/loss_no_sigma.png")
    plt.close()

def plot_loss_local(losses_list, losses_list_local, run_dir):
    fig, axes = plt.subplots(1, 2)

    axes = axes.ravel()
    axes[0].plot(losses_list)
    axes[0].set_title('Global loss')
    axes[0].grid(True)

    axes[1].plot(losses_list_local)
    axes[1].set_title('Local box loss')
    axes[1].grid(True)

    plt.savefig(f"{run_dir}/loss_local.png")
    plt.close()


def run_test(H, W, x, sigma_xyz, lrate, power, have_scheduler, break_times, model, n_samples, random_model, epochs, run_dir, max_steps, wind_step_interval, length, width, decay, device):

    no_break_burnt_list = no_break_gif(H, W, model, run_dir, max_steps, wind_step_interval, n_samples, device)   # GIF of the fire spread without firebreaks

    params = get_params(x, break_times, length, width, decay)
    firebreak = ManageFirebreak(H,W,device)
    for k in params.keys():
        firebreak.add_break(params[k])

    for i, p in enumerate(firebreak.parameters()):
        if i<len(x)-3:
            p.requires_grad = False

    losses_list, all_points, burned, losses_list_no_sigma, losses_list_local = train_loop_adaptive_sigma(
        H,
        W,
        model, 
        firebreak, 
        params, 
        action_step=len(params)-1,
        n_samples=n_samples,
        random_model=random_model,
        epochs=epochs, 
        lrate=lrate, 
        ensemble=1, 
        power=power,
        sigma_xyz=sigma_xyz,
        have_scheduler=have_scheduler,
        max_steps=max_steps,
        wind_step_interval=wind_step_interval,
        no_break_burnt_list = no_break_burnt_list,
        device=device
        )

    ensemble, firebreak_list, total_burned_list = get_ensemble(H, W, model, x, break_times, all_points, max_steps, wind_step_interval, length, width, decay, n_samples, device)
    plot_trajectory(H, W, ensemble, all_points, break_times, x, run_dir)
    plot_loss(losses_list, all_points, run_dir)

    plot_loss(losses_list_local, all_points, run_dir)
    plot_loss_no_sigma(losses_list, losses_list_no_sigma, run_dir)
    plot_loss_local(losses_list, losses_list_local, run_dir)


    np.save(f"{run_dir}/loss.npy", np.array(losses_list))
    np.save(f"{run_dir}/loss_local.npy", np.array(losses_list_local))
    np.save(f"{run_dir}/loss_no_sigma.npy", np.array(losses_list_no_sigma))

    np.save(f"{run_dir}/traj.npy", np.array(all_points))
    np.save(f"{run_dir}/burned.npy", np.array(burned))
    np.save(f"{run_dir}/final_burned_list.npy", total_burned_list)

    plot_burned_area(total_burned_list, run_dir, 'break')

    animate_traj(run_dir, ensemble)
    ani = create_gif(ensemble, firebreak_list, None, save=f'{run_dir}/break.gif')


def main(cfg):
    max_steps = 100 # @param {type:"integer"}
    wind_step_interval = 15 # @param {type:"integer"}

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(device)
    model, H, W = get_model(device)
    break_times = cfg['break_times']

    initial_point = cfg['initial_point']
    x = np.array(initial_point)
    x = x.astype(np.float64)
    x[0::3] /= H
    x[1::3] /= W
    x[2::3] /= 180

    sigma_xyz = cfg["sigma_xyz"]
    lrate = cfg["lrate"]
    n_samples = cfg["n_samples"]
    random_model = cfg["random_model"]   # different seed for each n_sample
    power = cfg['power']
    epochs = cfg['epochs'] #per sigma
    have_scheduler = cfg['have_scheduler']
    length = cfg['length']
    width = cfg['width']
    decay = cfg['decay']

    if len(epochs) != len(sigma_xyz):
        raise ValueError(f"Length mismatch of epochs and sigma")

    run_id = time.strftime("%Y%m%d-%H%M%S")
    run_name = f"run_{run_id}"
    run_dir = f'save_results/gausian_loss_ablation_test/{run_name}'
    os.makedirs(run_dir, exist_ok=True)

    config_path = f"{run_dir}/config.json"
    with open(config_path, "w") as f:
        json.dump({"type":cfg["type"], "sigma_xyz":sigma_xyz, "initial_point": initial_point, "n_samples":n_samples,
                    "random_model":random_model, "lrate":lrate, "epochs":epochs, "power":power,
                    "have_scheduler":have_scheduler, "break_times":break_times, "length":length, "width":width, "decay":decay}, f, indent=4)

    run_test(H, W, x, sigma_xyz, lrate, power, have_scheduler, break_times,
              model, n_samples, random_model, epochs, run_dir, max_steps,
                wind_step_interval, length, width, decay, device)

#if __name__ == '__main__':
#    main()
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML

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

def no_break_gif(H, W, model, run_dir, max_steps, wind_step_interval, device):

    params = get_params([], [])
    firebreak = ManageFirebreak(H, W, device)

    output_list, firebreak_list, total_burned = run_simulation(model, firebreak, params, device, max_steps, wind_step_interval, seed=42+0)

    total_burned_list = [total_burned]

    ensemble = np.array(output_list).astype(float)

    e_size = 22
    for i in range(1, e_size):
        output_list, firebreak_list, total_burned = run_simulation(model, firebreak, params, device, max_steps, wind_step_interval, seed=42+i)
        ensemble = ensemble + np.array(output_list).astype(float)
        total_burned_list.append(total_burned)

    ensemble = ensemble/(e_size)
    total_burned_list = np.array(total_burned_list)
    plot_burned_area(total_burned_list, run_dir, 'nobreak')

    ani = create_gif(ensemble, firebreak_list, initial_break_list=None, save=f'{run_dir}/nobreak.gif') #save='save_results/multibreaks/differentiable.gif'

def plot_burned_area(total_burned_list, run_dir, btype):

    plt.figure()
    plt.hist(total_burned_list, bins=20)
    plt.axvline(total_burned_list.mean(), color='red', linestyle='--', label=f'mean={total_burned_list.mean():.2f}')
    plt.axvline(np.median(total_burned_list), color='green', linestyle='--', label=f'median={np.median(total_burned_list):.2f}')
    plt.legend()
    plt.xlabel('Total burned area')
    plt.savefig(f'{run_dir}/burned_{btype}.png')


from matplotlib.animation import FuncAnimation
import numpy as np
import matplotlib.pyplot as plt

def animate_traj(run_dir, ensemble):
    points = np.load(f"{run_dir}/traj.npy")
    loss = np.load(f"{run_dir}/burned.npy")
    frames_per_segment = 4

    epochs = np.arange(len(points))
    x = points[:,1]
    y = points[:,0]
    angle = points[:,2]

    # Generate interpolated path
    path = []
    x_anim, y_anim, angle_anim, loss_anim = [], [], [], []

    for i in range(len(points) - 1):
        t = np.linspace(0, 1, frames_per_segment, endpoint=False)
        
        for alpha in t:
            path.append((1-alpha)*points[i] + alpha*points[i+1])

            x_anim.append((1-alpha)*x[i] + alpha*x[i+1])
            y_anim.append((1-alpha)*y[i] + alpha*y[i+1])
            angle_anim.append((1-alpha)*angle[i] + alpha*angle[i+1])
            loss_anim.append((1-alpha)*loss[i] + alpha*loss[i+1])

    path.append(points[-1])
    x_anim.append(x[-1])
    y_anim.append(y[-1])
    angle_anim.append(angle[-1])
    loss_anim.append(loss[-1])

    path = np.array(path)
    # ==================================================
    # Combined GIF: trajectory + metrics
    # ==================================================

    fig = plt.figure(figsize=(14, 6))

    # Left: image trajectory
    ax_img = fig.add_axes([0.03, 0.1, 0.4, 0.8])

    ax_img.imshow(ensemble[40])
    ax_img.set_xlim(250, 450)
    ax_img.set_ylim(390, 240)

    # full trajectory
    ax_img.plot(points[:,1], points[:,0], '--', color='gray')

    (point,) = ax_img.plot([], [], 'ro', markersize=5)

    # Right: 2x2 plots
    gs = fig.add_gridspec(2, 2,
        left=0.5, right=0.98, bottom=0.1, top=0.9,
        wspace=0.35, hspace=0.35
    )

    axs = [
        fig.add_subplot(gs[0,0]),
        fig.add_subplot(gs[0,1]),
        fig.add_subplot(gs[1,0]),
        fig.add_subplot(gs[1,1])
    ]

    epoch_anim = np.linspace(0,len(points)-1,len(x_anim))

    plot_data = [
        (loss_anim, "Burned area"),
        (angle_anim, "angle"),
        (y_anim, "x-coord"),
        (x_anim, "y-coord"),
        
    ]

    lines = []

    for ax, (data, label) in zip(axs, plot_data):

        ax.set_xlim(0,len(points)-1)

        ymin, ymax = min(data), max(data)
        pad = 0.05 * (ymax-ymin+1e-8)

        ax.set_ylim(ymin-pad,ymax+pad)

        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)

        line, = ax.plot([], [], linewidth=2)
        lines.append(line)


    # ==================================================
    # Animation update
    # ==================================================

    def update(frame):
        # ---- image point ----
        point.set_data(
            [path[frame,1]],
            [path[frame,0]]
        )
        # ---- metric plots ----
        epochs_now = epoch_anim[:frame+1]

        lines[0].set_data(epochs_now,loss_anim[:frame+1])
        lines[1].set_data(epochs_now,angle_anim[:frame+1])
        lines[2].set_data(epochs_now,y_anim[:frame+1])
        lines[3].set_data(epochs_now,x_anim[:frame+1])

        return (point, *lines)


    ani = FuncAnimation(fig, update, frames=len(path), interval=40, blit=True)
    ani.save(f"{run_dir}/animation.gif",fps=20)

    plt.close(fig)
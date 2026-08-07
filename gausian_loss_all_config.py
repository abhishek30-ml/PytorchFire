import json
import gausian_loss_ablation_test as single_run
import gausian_loss_ablation_test_multi as multi_run

with open("gausian_loss_configs.json") as f:
    configs = json.load(f)

for i, cfg in enumerate(configs):
    print(cfg)
    
    if cfg['type'] == 'single':
        single_run.main(cfg)
    elif cfg['type'] == 'multi':
        multi_run.main(cfg)
    else:
        raise ValueError(f"Unknown type: {cfg['type']}")

    print(f"Finished run {i}")
# Routine for setting up 
import brian2 as b2
import pandas as pd
import numpy as np
from time import time

from torch.distributions import Uniform
from automind.sim import runners, b2_interface
from automind.utils import data_utils, analysis_utils, plot_utils, dist_utils
from automind.analysis import analysis_runners




# from omegaconf import DictConfig, OmegaConf
# import hydra
# from hydra.core.hydra_config import HydraConfig
# OmegaConf.register_new_resolver("eval", eval)


# from time import time
# from multiprocessing import Pool, cpu_count
# import sys
# from pathlib import Path

# sys.path.append("../../../")

# from automind.utils import data_utils
# from automind.sim import b2_interface, runners
# from numpy import ceil
# import pandas as pd


# @hydra.main(version_base=None, config_path="../../conf/", config_name="config")
# def run_from_hydra(cfg: DictConfig):
#     print("========STARTING=========")
#     print("----  Sampling and saving prior... ----")
#     # get prior, prior samples, etc.
#     # prior, df_prior_samples, params_dict_default, params_dict_list = set_up_experiment(
#     #     experiment_name, n_samples, flag_test, proposal_path=posterior_path
#     # )
#     n_per_batch = cfg["infrastructure"]["n_per_batch"]

#     num_cores = cfg["infrastructure"]["num_cores"]

#     # check CPU count
#     print(f"CPU count: {cpu_count()}")
#     cpu_avail = cpu_count()
#     try:
#         from os import sched_getaffinity

#         print(f"CPU count from sched_getaffinity: {len(sched_getaffinity(0))}")
#         cpu_avail = len(sched_getaffinity(0))
#     except:
#         print("sched_getaffinity not available")

#     if cpu_avail < num_cores:
#         num_cores = cpu_avail
#         print(f"CPU count reduced to {num_cores} due to availability")

#     import experiment_config

#     if hasattr(cfg, "sample_datetime"):
#         # Simulate from saved posterior samples, data is one level above
#         hydra_path = str(Path(HydraConfig.get().run.dir).parents[0]) + "/"
#         (
#             _,
#             df_prior_samples,
#             params_dict_default,
#             params_dict_list,
#         ) = runners.set_up_for_presampled(
#             cfg,
#             hydra_path,
#             experiment_config,
#             runners.construct_experiment_settings_adex,
#         )
#     elif hasattr(cfg, "sample_path"):
#         # Simulate from arbitrary saved prior samples given path
#         hydra_path = cfg.sample_path
#         (
#             _,
#             df_prior_samples,
#             params_dict_default,
#             params_dict_list,
#         ) = runners.set_up_for_presampled(
#             cfg,
#             hydra_path,
#             experiment_config,
#             runners.construct_experiment_settings_adex,
#         )
#     else:
#         # Set up from scratch from prior samples
#         hydra_path = HydraConfig.get().run.dir
#         (
#             _,
#             df_prior_samples,
#             params_dict_default,
#             params_dict_list,
#         ) = runners.set_up_from_hydra(
#             cfg,
#             hydra_path,
#             experiment_config,
#             runners.construct_experiment_settings_adex,
#         )
#     # Print path for simulation
#     print("Simulation path: ", hydra_path)

#     # Set up brian2 cache
#     from os import getpid, path

#     cache_path = path.abspath(hydra_path + f"/data/.brian_cache-pid-{getpid()}/") + "/"
#     print(f"Brian2 cache: {cache_path}")
#     b2_interface.set_b2_cache(cache_path, True)
#     import brian2 as b2

#     print(f"Brian2 cache confirm: {b2.prefs.codegen.runtime.cython.cache_dir}")

#     n_samples = len(df_prior_samples)
#     filename_samples_ran = (
#         params_dict_default["path_dict"]["data"]
#         + f"{params_dict_default['params_settings']['batch_seed']}_prior_samples_ran.csv"
#     )

#     # run simulations
#     print("----  Running simulations... ----")
#     n_batches = int(ceil(n_samples / n_per_batch))
#     for i_b in range(n_batches):
#         i_start, i_end = i_b * n_per_batch, (i_b + 1) * n_per_batch
#         ### RUN RUN RUN
#         with Pool(num_cores) as pool:
#             start_time = time()
#             sim_collector = pool.map(
#                 runners.adex_simulator, params_dict_list[i_start:i_end]
#             )

#         print("\n-----")
#         print(f"[batch {i_b+1}/{n_batches}]: simulation time", time() - start_time)
#         # print("----  Saving and plotting raw data... ----")
#         # save and plot
#         h5_file_path = data_utils.save_h5_and_plot_raw(sim_collector, do_plot_ts=False)

#         # align and append simulated prior samples to csv
#         df_prior_samples_ran = data_utils.process_simulated_samples(
#             sim_collector, df_prior_samples.iloc[i_start:i_end]
#         )
#         df_prior_samples_ran.to_csv(
#             filename_samples_ran,
#             mode="a",
#             header=(not Path(filename_samples_ran).exists()),
#         )  # Save header only if file does not exist

#         # clear b2 cache
#         b2_interface.clear_b2_cache(cache_path)
#         print("-----")

#     # Check how many failed.
#     df_prior_samples_ran = pd.read_csv(
#         params_dict_default["path_dict"]["data"]
#         + f"{params_dict_default['params_settings']['batch_seed']}_prior_samples_ran.csv",
#         index_col=0,
#     )

#     n_failed = len(
#         df_prior_samples_ran[df_prior_samples_ran["params_settings.real_run_time"] == 0]
#     )
#     print(f"{n_failed} out of {len(df_prior_samples_ran)} failed.")

#     print("========DONE=========")


# if __name__ == "__main__":
#     run_from_hydra()

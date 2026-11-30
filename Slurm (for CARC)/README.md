We compare our algorithm MEPI, with MEMQ and FedSynQ.

**How to run**
There are 3 maps: FrozenLake (8x8), FrozenLake (12x12) and Taxi-v4.
The algorithms are run via:
run_sim_carc.py for FrozenLake (8x8)
run_sim_12x12.py for FrozenLake (12x12)
run_sim_taxi.py for Taxi-v4
Slurm versions are for parallel computation in a server.
These plots give the comparison for a fixed number of K (environments in the paper)

In order to get comparison vs K instead of vs time:
sbatch k_sweep_12x12.slurm 
sbatch k_sweep_taxi.slurm

**The problem**
All compared algorithms claim 1/K scaling behavior this holds for MEPI, plots attached however the other 2 algorithms get worse as K increases. We are interested in parameter tuning 
so that the other two algorithms behave more expected with their respective theoratical claims.

**Related Folders**
Papers folder: MEPI paper most importantly MEPI.pdf
We additionally need feedback on this paper for a TSP submission.
MEMQ.pdf and FedSynQ.pdf

**Related Plots**
The behavior of vs K plots in maps 12x12 and Taxi are given in Plots folder.


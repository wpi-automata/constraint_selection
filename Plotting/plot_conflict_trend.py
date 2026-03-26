# plot_total_time_vs_distance.py
import matplotlib.pyplot as plt

###### SINGLE AGENT 2 GOALS #######

# Switching data
distance = [1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
T1_switch = [82, 82.8, 84.4, 84.9, 86.2, 87.8, 90.6]
# T2_switch = [52, 52.9, 54.5, 55, 56.4, 57.9, 61]

# Non-switching data
# T1_nonswitch = [45, 45.1, 46.3, 49.2, 53.2, 56.4, 72.7]
T2_nonswitch = [78.3, 77.7, 78.9, 82.6, 86.8, 90.3, 106.3]

fig, ax = plt.subplots(figsize=(8, 6))

ax.plot(distance, T1_switch, 'o-b', linewidth=2, markersize=6,
        label='Switching')

ax.plot(distance, T2_nonswitch, 'o-r', linewidth=2, markersize=6,
        label='No switching')

ax.set_xlabel('Conflict (Manhattan) Distance between Goal 1 and obstacle')
ax.set_ylabel('Total Time (s)')
# ax.set_title('Completion Time vs Conflict Distance')

ax.grid(True, linestyle='--', alpha=0.6)
ax.legend()

fig.tight_layout()

##### SINGLE INTEGRATOR DYNAMICS, MULTI-AGENT ######

# ── Data ───────
cases = ["6 Agents 3 Goals", "9 Agents 6 Goals", "12 Agents 7 Goals",
         "15 Agents 10 Goals", "19 Agents 14 Goals"]

no_switch_avg          = [283.84,   447.27,   624.48,   809.31,  1072.48]
cos_sim_avg            = [307.77,   560.21,   806.69,  1090.29,  1451.34]
no_switch_timeout_avg  = [2285.368, 2816.344, 3905.914, 4559.114, 5607.658]
cos_sim_timeout_avg    = [1528.988, 3033.438, 3748.55,  4066.132, 4169.812]
no_switch_timeout_pct  = [20.60,    24.80,    35.00,    40.80,    50.80]
cos_sim_timeout_pct    = [12.60,    26.40,    32.00,    33.40,    33.00]

### Figure 2

cases = ['6 agents \n3 goals', '9 agents \n5 goals', '12 agents \n7 goals', '15 agents \n10 goals', '19 agents \n14 goals']
no_switch_timeout = [20.60, 24.80, 35.00, 40.80, 50.80]
cos_sim_timeout   = [12.60, 26.40, 32.00, 33.40, 33.00]

fig2, ax2 = plt.subplots(figsize=(8, 5))
ax2.plot(cases, no_switch_timeout, color='red',  marker='o', label='No Switching')
ax2.plot(cases, cos_sim_timeout,   color='blue', marker='o', label='Switching (Cos Sim)')
ax2.set_xlabel('Case (Agents / Goals)')
ax2.set_ylabel('Timeout Rate (%)')
# ax2.set_title('Figure 2: Timeout Percentage by Case')
ax2.legend()
ax2.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()

### Figure 3

no_switch_avg         = [283.84,  447.27,  624.48,  809.31,  1072.48]
no_switch_timeout_avg = [2285.368, 2816.344, 3905.914, 4559.114, 5607.658]
cos_sim_avg           = [307.77,  560.21,  806.69,  1090.29, 1451.34]
cos_sim_timeout_avg   = [1528.988, 3033.438, 3748.55, 4066.132, 4169.812]

fig3, ax3 = plt.subplots(figsize=(8, 5))

ax3.plot(cases, no_switch_timeout_avg, color='red',  linestyle='-',  marker='o', label='No Switching (with timeouts)')
ax3.plot(cases, cos_sim_timeout_avg,   color='blue', linestyle='-',  marker='o', label='Switching (with timeouts)')
ax3.plot(cases, no_switch_avg,         color='red',  linestyle='--', marker='o', label='No Switching (without timeouts)')
ax3.plot(cases, cos_sim_avg,           color='blue', linestyle='--', marker='o', label='Switching (without timeouts)')

ax3.set_xlabel('Case (Agents / Goals)')
ax3.set_ylabel('Average Completion Time (s)')
# ax3.set_title('Figure 3: Average Completion Time by Case')
ax3.legend()
ax3.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

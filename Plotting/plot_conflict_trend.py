# plot_total_time_vs_distance.py
import matplotlib.pyplot as plt

# Switching data
distance = [1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
T1_switch = [82, 82.8, 84.4, 84.9, 86.2, 87.8, 90.6]
# T2_switch = [52, 52.9, 54.5, 55, 56.4, 57.9, 61]

# Non-switching data
# T1_nonswitch = [45, 45.1, 46.3, 49.2, 53.2, 56.4, 72.7]
T2_nonswitch = [78.3, 77.7, 78.9, 82.6, 86.8, 90.3, 106.3]

plt.figure(figsize=(7, 5))
plt.plot(distance, T1_switch, 'o-b', label='Total time (switching)')
# plt.plot(distance, T2_switch, 's--b', label='Switching: Total T (T2)')
# plt.plot(distance, T1_nonswitch, 'o-r', label='Non-Switching: Total T (T1)')
plt.plot(distance, T2_nonswitch, 's--r', label='Total time (without switching)')

plt.xlabel('Conflict (Manhattan) Distance between Goal 1 and obstacle')
plt.ylabel('Total Time (s)')
plt.title('Completion time vs conflict distance')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()
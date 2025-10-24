import numpy as np
import subprocess
import matplotlib.pyplot as plt
import time
import os

# Set Matplotlib backend to Agg for headless environment
os.environ['MPLBACKEND'] = 'Agg'

class ClockEnv:
    def __init__(self, precision='ns'):
        """Initialize environment with real or simulated clock data."""
        self.precision = precision
        self.target = 10.0 if precision == 'ns' else 5.0  # Target offset: 10 ns for PTP, 5 ms for NTP
        self.offset = self._get_initial_offset()
        self.step_count = 0
        print(f"Initialized {('PTP' if precision == 'ns' else 'NTP')} environment with offset {self.offset:.2f} {precision}")

    def _get_initial_offset(self):
        """Fetch initial offset from hardware or simulate if unavailable."""
        try:
            if self.precision == 'ns':  # PTP offset from ptp4l
                ptp_output = subprocess.run(['ptp4l', '-m'], capture_output=True, text=True, timeout=5, check=False).stdout
                return float(ptp_output.split('offset')[-1].split()[0]) if 'offset' in ptp_output else self.target + np.random.uniform(-5.0, 5.0)
            else:  # NTP latency from ntpstat or ntpq
                try:
                    ntp_output = subprocess.run(['ntpstat'], capture_output=True, text=True, timeout=5, check=False).stdout
                    return float(ntp_output.split('time offset')[-1].split()[0]) if 'time offset' in ntp_output else self.target + np.random.uniform(-5.0, 5.0)
                except FileNotFoundError:
                    ntpq_output = subprocess.run(['ntpq', '-p'], capture_output=True, text=True, timeout=5, check=False).stdout
                    return float(ntpq_output.split('\n')[2].split()[7]) if len(ntpq_output.split('\n')) > 2 else self.target + np.random.uniform(-5.0, 5.0)
        except (subprocess.TimeoutExpired, ValueError, IndexError) as e:
            print(f"Hardware fetch failed: {e}. Using simulated offset.")
            return self.target + np.random.uniform(-5.0, 5.0)

    def step(self, action):
        """Perform one step of adjustment based on action."""
        self.step_count += 1
        # Simulate new offset with noise, adjusted by action
        noise = np.random.uniform(-0.5, 0.5)
        adjustment = 0.1 if action == 1 and self.precision == 'ns' else 0.05 if action == 1 else 0
        self.offset = self.offset + noise - adjustment
        # Enhanced reward: penalize deviation and encourage target proximity
        reward = -abs(self.offset - self.target) * 0.1 - (1 if abs(self.offset - self.target) > 2.0 else 0)
        done = self.step_count >= 360
        print(f"Step {self.step_count}, Offset: {self.offset:.2f} {self.precision}, Reward: {reward:.2f}")
        return self.offset, reward, done

def q_learning_agent(env, episodes=100):
    """Train Q-learning agent to adjust clock offsets."""
    q_table = np.zeros((2, 360))  # 2 actions (0: no adjust, 1: adjust), 360 states
    alpha, gamma, epsilon = 0.1, 0.9, 0.2  # Increased epsilon for more exploration
    final_offsets = []
    offsets_history = []

    for episode in range(episodes):
        state = 0
        env = ClockEnv(precision=env.precision)
        offset_track = []
        while not env.step_count >= 360:
            if np.random.random() < epsilon:
                action = np.random.randint(0, 2)
            else:
                action = np.argmax(q_table[:, state])
            offset, reward, done = env.step(action)
            offset_track.append(offset)
            new_state = min(int(abs(offset) * 10), 359)  # State based on offset magnitude
            q_table[action, state] += alpha * (reward + gamma * np.max(q_table[:, new_state]) - q_table[action, state])
            state = new_state
        final_offsets.append(offset)
        offsets_history.append(offset_track)
        if episode % 10 == 0:
            unit = 'ns' if env.precision == 'ns' else 'ms'
            print(f"Episode {episode}, Final Offset: {offset:.2f} {unit}")

    avg_offsets = np.mean(offsets_history, axis=0)
    print(f"Training completed. Average offset deviation: {np.mean([abs(o - env.target) for o in final_offsets]):.2f} {unit}")
    return final_offsets, q_table, avg_offsets

def generate_diagram(avg_offsets, precision):
    """Generate a diagram of offset trends with target line."""
    plt.figure(figsize=(12, 6))
    label = f'{("PTP" if precision == "ns" else "NTP")} Offset ({precision})'
    plt.plot(range(len(avg_offsets)), avg_offsets, label=label, color='blue' if precision == 'ns' else 'green')
    plt.axhline(y=10.0 if precision == 'ns' else 5.0, color='r', linestyle='--', label='Target')
    plt.title('Intelligent Clock Adjustment Trends')
    plt.xlabel('Steps')
    plt.ylabel(f'Offset ({precision})')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'clock_adjustment_diagram_{precision}.png')
    plt.close()
    print(f"Data presented in diagram form as clock_adjustment_diagram_{precision}.png")

# Run for PTP (ns)
print("Starting PTP (ns) simulation/training...")
ptp_env = ClockEnv(precision='ns')
ptp_offsets, ptp_q_table, ptp_avg_offsets = q_learning_agent(ptp_env)
print(f"Average PTP Final Offset: {np.mean(ptp_offsets):.2f} ns")
generate_diagram(ptp_avg_offsets, 'ns')

# Run for NTP (ms)
print("Starting NTP (ms) simulation/training...")
ntp_env = ClockEnv(precision='ms')
ntp_offsets, ntp_q_table, ntp_avg_offsets = q_learning_agent(ntp_env)
print(f"Average NTP Final Offset: {np.mean(ntp_offsets):.2f} ms")
generate_diagram(ntp_avg_offsets, 'ms')

# View commands
print("View script - cat /home/lab_adm/script_output.log")
print("View - python3 /home/lab_adm/intelligent_clock_adjustment.py")
print("Diagram view plot - eog /home/lab_adm/clock_adjustment_diagram_ns.png or eog /home/lab_adm/clock_adjustment_diagram_ms.png")

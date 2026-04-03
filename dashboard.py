import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import control

st.title("Magnetic Levitation PID Simulator")

# Sidebar controls
Kp = st.sidebar.slider("Kp", 0.0, 300.0, 80.0)
Ki = st.sidebar.slider("Ki", 0.0, 100.0, 8.0)
Kd = st.sidebar.slider("Kd", 0.0, 100.0, 18.0)
N  = st.sidebar.slider("Derivative Filter N", 1.0, 100.0, 20.0)

X0 = st.sidebar.slider("Target Height (mm)", 5.0, 30.0, 10.0) / 1000
x_init = st.sidebar.slider("Initial Height (mm)", 5.0, 30.0, 13.0) / 1000

disturbance_enabled = st.sidebar.checkbox("Enable Disturbance", value=False)


M = 0.05
G = 9.81
K_mag = 5e-4

I0 = np.sqrt(M * G * X0**2 / K_mag)

current_log = []
error_log = []


def disturbance(t):
    if disturbance_enabled and 0.4 < t < 0.42:
        return 0.5
    return 0.0


def maglev_ode(t, state):
    x, xdot, integral, d_filt, prev_err = state

    err = X0 - x
    dt = 0.001

    d_raw = (err - prev_err) / dt
    d_filt = d_filt + dt * N * (d_raw - d_filt)

    u = Kp * err + Ki * integral + Kd * d_filt

    I = np.clip(I0 + u, 0, 3 * I0)

    Fmag = K_mag * I**2 / max(x, 1e-4)**2
    acc = (Fmag - M * G + disturbance(t)) / M

    current_log.append(I)
    error_log.append(err)

    return [xdot, acc, err, d_filt, err]


current_log.clear()
error_log.clear()

t = np.linspace(0, 1.0, 1000)

sol = solve_ivp(
    maglev_ode,
    (0, 1.0),
    [x_init, 0, 0, 0, X0 - x_init],
    t_eval=t,
    max_step=0.001
)

x = sol.y[0]


st.metric("Final Height", f"{x[-1]*1000:.2f} mm")
st.metric("Maximum Current", f"{max(current_log)*1000:.1f} mA")
st.metric("Maximum Error", f"{max(np.abs(error_log))*1000:.2f} mm")

overshoot = (np.max(x) - X0) / X0 * 100
settling_error = abs(x[-1] - X0) * 1000

st.metric("Overshoot", f"{overshoot:.1f}%")
st.metric("Steady-State Error", f"{settling_error:.2f} mm")


fig, ax = plt.subplots()
ax.plot(sol.t * 1000, x * 1000, label="Ball Height")
ax.axhline(X0 * 1000, linestyle="--", color="red", label="Setpoint")
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Height (mm)")
ax.grid(True)
ax.legend()
st.pyplot(fig)


fig2, ax2 = plt.subplots()
ax2.plot(sol.t[:len(current_log)] * 1000, np.array(current_log) * 1000)
ax2.set_xlabel("Time (ms)")
ax2.set_ylabel("Current (mA)")
ax2.set_title("Electromagnet Current")
ax2.grid(True)
st.pyplot(fig2)


b = -2 * K_mag * I0 / (M * X0**2)
a = 2 * G / X0

plant = control.tf([b], [1, 0, -a])
s = control.tf('s')
C = Kp + Ki/s + Kd * (N*s)/(s + N)

closed_loop = control.feedback(C * plant, 1)
poles = control.poles(closed_loop)

stable = np.all(np.real(poles) < 0)

if stable:
    st.success("System is Stable")
else:
    st.error("System is Unstable")

st.write("Closed-loop poles:")
st.write(poles)


fig3, ax3 = plt.subplots(figsize=(2,6))
ax3.set_xlim(0, 1)
ax3.set_ylim(0, 35)

# Magnet at top
ax3.add_patch(plt.Rectangle((0.3, 32), 0.4, 2, color='black'))

# Ball
ball_y = x[-1] * 1000
circle = plt.Circle((0.5, ball_y), 1.0, color='blue')
ax3.add_patch(circle)

ax3.set_xticks([])
ax3.set_ylabel("Height (mm)")
st.pyplot(fig3)
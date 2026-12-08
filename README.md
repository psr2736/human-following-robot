<div align="center">

# Human Following Robot

**Team: System of a Signal**

Aravind Nair &nbsp;·&nbsp; Arnav Chauhan &nbsp;·&nbsp; Pritika Sinharay

</div>

---

## 1. Theory

### 1.1 Person Detection and Recognising the Target

- The robot uses YOLOv8n to detect people in front of the camera.
- Each detection has a confidence score between 0 and 1, which says how sure the detector is that the box contains a person.
- To identify the person, it converts the body or facial features into a vector and compares them with the stored features of the target person. If the similarity score is above a particular threshold, the person is recognised as the target.

### 1.2 Distance and Direction from Camera

- The robot estimates distance using the pinhole camera principle.
- It calculates distance using the height of the bounding box:

$$
d = \frac{fH}{h}
$$

- Where $H$ is the person's actual height, $h$ is the height of the bounding box and $f$ is the camera's focal length.
- The person's direction is calculated by comparing the centre of their bounding box with the centre of the image:

$$
\tan \theta = \frac{u - c_x}{f}
$$

- Where $u$ is the centre of the bounding box, and $c_x$ is the image centre.

### 1.3 Obstacle Sensing

- The robot uses ultrasonic and IR sensors to detect obstacles in its path.
- The ultrasonic sensor sends out a 40 kHz sound pulse and measures the time $t$ taken for its echo to return. The sound travels to the object and back, so the distance is half the total path:

$$
\text{distance} = \frac{\text{speed of sound} \times t}{2} = \frac{343 \times t}{2}
$$

- Essentially they act as a radar.
- The IR sensor uses infrared light to detect nearby objects and returns a simple yes or no signal on whether an object is detected by it.

### 1.4 Kalman Filter Theory

Predict, then correct the prediction by a fraction $K$ of the error.

**State-space model** (Chatfield). $\boldsymbol\theta_t$ is the hidden state, $X_t$ the measurement. $N(0, \sigma^2)$ means normal with mean 0 and variance $\sigma^2$.

$$
\text{Observation equation:}\quad X_t = \mathbf{h}_t^{\mathsf T}\boldsymbol{\theta}_t + n_t, \qquad n_t \sim N(0,\ \sigma_n^2)
$$

$$
\text{System equation:}\quad \boldsymbol{\theta}_t = G_t\,\boldsymbol{\theta}_{t-1} + \mathbf{w}_t, \qquad \mathbf{w}_t \sim N(\mathbf{0},\ W_t)
$$

- $G_t$: how the state moves on. $\mathbf w_t$: random change, variance $W_t$.
- $\mathbf h_t$: what the sensor sees. $n_t$: sensor noise, variance $\sigma_n^2$.

**Local level model.** One wandering number $\mu_t$ ($G = 1$, $h = 1$):

$$
X_t = \mu_t + n_t, \qquad \mu_t = \mu_{t-1} + w_t
$$

**Linear growth model.** A level $\mu_t$ plus a slope $\beta_t$; $\Delta$ is the time step:

$$
X_t = \mu_t + n_t, \qquad \mu_t = \mu_{t-1} + \Delta\,\beta_{t-1} + w_{1,t}, \qquad \beta_t = \beta_{t-1} + w_{2,t}
$$

$$
\boldsymbol{\theta}_t = \begin{pmatrix} \mu_t \\ \beta_t \end{pmatrix}, \qquad G = \begin{pmatrix} 1 & \Delta \\ 0 & 1 \end{pmatrix}, \qquad \mathbf{h} = \begin{pmatrix} 1 \\ 0 \end{pmatrix}
$$

The slope is never measured; the filter infers it.

**Random-walk noise.** In the local level model the level $\mu_t$ is a random walk, and in the linear growth model the slope $\beta_t$ is. Each step adds an independent random change $\mathbf w_t$ with variance $W$, and variances of independent changes add up. So the uncertainty about the state keeps growing for as long as no measurement arrives to correct it.

**Kalman recursion.** A hat ($\hat{\boldsymbol\theta}$) marks an estimate; $t|t-1$ means predicted for $t$ from data up to $t-1$. $P_t$ is the uncertainty (covariance matrix) of the estimate.

$$
\text{Predict:}\quad \hat{\boldsymbol\theta}_{t|t-1} = G_t\,\hat{\boldsymbol\theta}_{t-1}, \qquad P_{t|t-1} = G_t\,P_{t-1}\,G_t^{\mathsf T} + W_t
$$

$$
\text{Update:}\quad e_t = X_t - \mathbf{h}_t^{\mathsf T}\hat{\boldsymbol\theta}_{t|t-1}, \qquad S_t = \mathbf{h}_t^{\mathsf T} P_{t|t-1}\,\mathbf{h}_t + \sigma_n^2, \qquad \mathbf{K}_t = \frac{P_{t|t-1}\,\mathbf{h}_t}{S_t}
$$

$$
\hat{\boldsymbol\theta}_t = \hat{\boldsymbol\theta}_{t|t-1} + \mathbf{K}_t\,e_t, \qquad P_t = P_{t|t-1} - \mathbf{K}_t\,\mathbf{h}_t^{\mathsf T}\,P_{t|t-1}
$$

- Predict: the guess moves on and gets less certain, because $W_t$ is added.
- $e_t$: measured minus expected. $S_t$: its variance (the filter's uncertainty plus the sensor's).
- $\mathbf K_t$ near 1: trust the measurement. Near 0: trust the prediction.
- Update: the guess gets more certain.
- No measurement: the update is skipped and only the predict step runs, so $W_t$ is added again at every step. For the local level model, after $k$ missed measurements $P = P_0 + kW$.

**Probabilities from the normal distribution.** Because both noises are normal, the filter's prediction of the next measurement is also normal:

$$
X_t \sim N\!\left(\mathbf{h}_t^{\mathsf T}\hat{\boldsymbol\theta}_{t|t-1},\ S_t\right)
$$

So the probability of any measurement is read straight from this normal distribution, using only the variances the filter already has. No separate Bayesian model is needed:

$$
p(X_t) = \frac{1}{\sqrt{2\pi S_t}}\,\exp\!\left(-\frac{e_t^2}{2 S_t}\right)
$$

The number $e_t^2 / S_t$ (the normalised squared error) says how surprising a measurement is. A measurement is accepted only if $e_t^2 / S_t \le \gamma$, where $\gamma$ is taken from the chi-square distribution (6.63 keeps 99% of true measurements when one value is measured).

**Example 1 (local level).** Guess 1.50 m (variance 0.04), $W = 0.01$, measurement 1.40 m ($\sigma_n^2 = 0.0049$).

1. Predict: 1.50 m, variance 0.05.
2. Gain: $K = 0.05 / 0.0549 = 0.911$.
3. Update: 1.409 m, variance 0.0045 ($\sigma = 0.067$ m).

**Example 2 (linear growth).** You walk away at 0.5 m/s, $\Delta = 0.1$ s; the filter starts at speed 0.

| Step | Measured (m) | Predicted (m) | New distance (m) | New speed (m/s) |
| --- | --- | --- | --- | --- |
| 1 | 1.45 | 1.400 | 1.438 | 0.25 |
| 2 | 1.50 | 1.463 | 1.490 | 0.40 |
| 3 | 1.55 | 1.531 | 1.543 | 0.46 |
| 4 | 1.60 | 1.589 | 1.596 | 0.48 |
| 5 | 1.65 | 1.644 | 1.647 | 0.49 |
| 6 | 1.70 | 1.696 | 1.698 | 0.50 |

It learns your speed in 6 photos without ever measuring speed.

**Example 3 (is it you?).** Back at step 2 of Example 1, the prediction is 1.50 m with $S = 0.05 + 0.0049 = 0.0549$.

| Measurement | $e_t$ | $e_t^2 / S_t$ | Accepted ($\le 6.63$)? |
| --- | --- | --- | --- |
| 1.40 m | −0.10 | 0.18 | Yes |
| 2.20 m | +0.70 | 8.93 | No |

From the normal distribution, the 2.20 m measurement is $e^{-(8.93 - 0.18)/2} \approx 1/80$ as likely as the 1.40 m one, so it is treated as someone else.

**Example 4 (coast timeout).** After Example 1 the variance is 0.0045. If the next photos miss you, each one adds $W = 0.01$: 0.0145, 0.0245, 0.0345, … With an example limit of $\sigma_{\max} = 0.3$ m (variance 0.09), the filter gives up after $(0.09 - 0.0045)/0.01 \approx 9$ missed photos, about 0.9 s at 10 photos per second.

---

### 1.5 The Robotic Model

Two linear growth models side by side, plus the robot's own motion.

**State.**

$$
\boldsymbol{\theta}_t = \begin{pmatrix} \varphi_t \\ \omega_t \\ d_t \\ v_t \end{pmatrix} \qquad \begin{matrix} \text{bearing (rad)} \\ \text{bearing rate (rad/s)} \\ \text{distance (m)} \\ \text{your walking speed away (m/s)} \end{matrix}
$$

**System equation** ($\Delta \approx 0.1$ s):

$$
G = \begin{pmatrix} 1 & \Delta & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 1 & \Delta \\ 0 & 0 & 0 & 1 \end{pmatrix}, \qquad \boldsymbol{\theta}_t = G\,\boldsymbol{\theta}_{t-1} + \Gamma\,\mathbf{u}_t + \mathbf{w}_t
$$

New bearing = old bearing + $\Delta \times$ rate. The same for distance.

**The robot's motion, $\mathbf u_t$.** Each step the robot turns left by $\Delta\psi$ and drives $\Delta s$; $\Gamma$ adds $\mathbf u_t$'s two entries to bearing and distance. Turning lowers $\varphi$ by $\Delta\psi$. Driving $\Delta s$ cuts $d$ by $\Delta s\cos\varphi$ and swings $\varphi$ by $\Delta s\sin\varphi/d$.

$$
\mathbf{u}_t = \begin{pmatrix} -\Delta\psi + \Delta s\,\sin\varphi\,/\,d \\ -\Delta s\,\cos\varphi \end{pmatrix}, \qquad \Gamma = \begin{pmatrix} 1 & 0 \\ 0 & 0 \\ 0 & 1 \\ 0 & 0 \end{pmatrix}
$$

$$
\Delta s = \frac{\Delta s_L + \Delta s_R}{2}, \qquad \Delta\psi = \frac{\Delta s_R - \Delta s_L}{b}
$$

$\Delta s_L$, $\Delta s_R$ = left and right wheel travel, as commanded by the ESP32 (no encoders); $b = 0.14$ m between the wheels.

**Model noise $W$ (random walk).** The bearing rate $\omega$ and your walking speed $v$ are random walks: each step a random acceleration changes them by a small random amount, and $W$ is the variance of that change. Bearing and distance pick up the same uncertainty through $\Delta$. $W_{\text{pair}}$ is $W$'s block for each (level, rate) pair, with acceleration held constant over a step: $\sigma = 1.0$ m/s² for distance, 2.0 m/s² sideways for bearing (divided by $d$).

$$
W_{\text{pair}} = \sigma^2 \begin{pmatrix} \Delta^4/4 & \Delta^3/2 \\ \Delta^3/2 & \Delta^2 \end{pmatrix}
$$

**Observation.** Two measurements $\mathbf X_t$, so $\mathbf h$ becomes a $2 \times 4$ matrix $H$, and $\sigma_n^2$ becomes the $2 \times 2$ noise matrix $N$:

$$
\mathbf{X}_t = \begin{pmatrix} \varphi_m \\ d_m \end{pmatrix} = H\boldsymbol{\theta}_t + \mathbf{n}_t, \qquad H = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 0 & 1 & 0 \end{pmatrix}, \qquad N = \begin{pmatrix} \sigma_\varphi^2 & 0 \\ 0 & \sigma_d^2 \end{pmatrix}
$$

$$
S_t = H P_{t|t-1} H^{\mathsf T} + N, \qquad K_t = P_{t|t-1} H^{\mathsf T} S_t^{-1}
$$

If your head and feet are both out of the photo, only the bearing is used (the first row of $H$).

**Is this detection you?** The predicted measurement is normal, $\mathbf X_t \sim N(H\hat{\boldsymbol\theta}_{t|t-1},\ S_t)$. For each detected person, with error $\mathbf e_t = \mathbf X_t - H\hat{\boldsymbol\theta}_{t|t-1}$:

$$
D^2 = \mathbf{e}_t^{\mathsf T} S_t^{-1} \mathbf{e}_t, \qquad p(\mathbf X_t) = \frac{1}{2\pi\sqrt{|S_t|}}\,\exp\!\left(-\frac{D^2}{2}\right)
$$

- A detection is used only if $D^2 \le \gamma$, with $\gamma$ from the chi-square distribution (9.21 keeps 99% of true detections for two measurements; 6.63 when only the bearing is used).
- If several people pass, the one with the highest probability (smallest $D^2$) updates the track.
- These probabilities come directly from the normal distribution set by the variances $P$ and $N$. They are not calculated with a separate Bayesian model.

**Coast timeout.** When no detection passes, the robot is in COAST: the update is skipped and only the predict step runs,

$$
P_{t|t-1} = G\,P_{t-1}\,G^{\mathsf T} + W
$$

so the variance grows every step. It grows faster and faster, because the uncertain rates are multiplied by $\Delta$ and add to the bearing and distance uncertainty. COAST ends, and the robot switches to SEARCH, when the standard deviation of the predicted position ($\sqrt{P_{dd}}$ for distance, $\sqrt{P_{\varphi\varphi}}$ for bearing) passes a set limit. This means:

- a confident track (small $P$) coasts longer, and a shaky one gives up sooner;
- a larger $W$ (you might move more) gives a shorter coast;
- the gate cannot become so wide that it accepts a stranger, because $S_t$ contains $P$ and the coast ends before $P$ gets that large.

**Predict to now.** Photos are 50 to 100 ms old by the time they are processed, so before driving, the robot predicts once more, up to the present.

---

## 2. Implementation

### 2.1 Hardware

- Raspberry Pi 5 - Microprocessor. Handles the camera and the ML model.
- Pi Camera Module 3 Wide - 102 degree field of view, tilted at approximately 25 degrees with respect to the vertical.
- ESP32 Devkit - Used to handle the motors, ultrasonics, and IRs.
- L298N Motor Driver - Drives the two DC motors with PWM signals.
- Ultrasonic Sensors - Placed at 30, −30 and 0 degrees, thus acting as a radar.
- Infrared Sensors - Used to detect obstacles in the rear with a 7 cm range.
- Powerbank - Used to power the Raspberry Pi.

### 2.2 Division of Work

- Raspberry Pi 5 - Uses Python as its main language. Main tasks it performs are detection, recognition, the Kalman filter model, control and the website. Has an update rate of 10 frames per second.
- ESP32 Devkit Module - Coded in Arduino C++. Main tasks are reading sensors, driving motors and obstacle detection.

### 2.3 Software Flow of Pi

- First, the robot tries to match the face of the person in the camera view.
- If it matches the target, it locks onto the person.
- Each new person is scored by whether they look more like the target, which decides whether to follow the person.
- It locates each person, estimating distance from the bounding box height and direction from the angle between the centre of the bounding box and the centre of the frame.
- It uses a Kalman filter to predict where the target should be. Each detection's probability is taken from the normal distribution given by the filter's variances; detections that are too unlikely are ignored, and the most likely one corrects the prediction.
- It decides the state: Idle, Acquire, Follow, Coast, Search or Lost. While coasting it follows the prediction alone, and it switches to Search once the filter's variance grows past its limit.
- It controls the direction in which it moves by sending speed commands through the ESP32 to the motors.

### 2.4 Operating Without a Monitor

- The Pi creates its own Wi-Fi hotspot (RobotPi), which allows a phone to join it and open the webpage served by the robot.
- This webpage shows a live camera view, the current state and any obstacle detected, and includes "go" and "stop" buttons.

### 2.5 Testing

- Camera Only Mode - To check whether the person is detected correctly, and whether the target gets locked.
- Sensor and motor check - Sensor readings and motor directions were checked along with speed determination.
- ESP32 standalone test - Motors and sensors tested.
- LED Bench Version - Acted as a debug system for obstacle detection and odometry.

---

## References

- C. Chatfield, *The Analysis of Time Series: An Introduction with R*, Seventh Edition.

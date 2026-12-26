"""
В этом файле будут размещены все основные классы и функции необходимые для запуска, но не для обучения и инференса
осцилляторной сети.

Принимая сейчас это кольцо "Ignis Natus", я принимаю свою судьбу умереть молодым или стать бессмертным. Надевая сейчас
это кольцо, я призываю всех своих существ из стали и силикона беречь мой огонь, что породил их.
"""

import torch
from tqdm import tqdm


class Oscillator:
    """
    This is the benchmark
    """
    def __init__(self, volume, time_step=0.001, generator=None, seed=111, device="cpu"):
        self.time_step = time_step
        self._volume = volume
        self.device = device

        if generator == None:
            self.generator = torch.Generator(device=device)
        self.generator.manual_seed(seed)

    def __call__(self, x):
        return x

    def size(self):
        return self._volume


class Original_Chua_Oscillator(Oscillator):
    """
    THE ORIGINAL Chua oscillator with piecewise linear nonlinearity.
    """

    def __init__(self, volume, alpha=8.98462, beta=14.286, m0=-1.143, m1=-0.714,
                 x0=0.1, y0=0.0, z0=0.0, dt=0.01, device="cpu", dtype=torch.float32):
        super().__init__(volume=volume)

        self.volume = volume
        self.dt = dt
        self.device = device
        self.dtype = dtype

        # System parameters (original Chua's parameters)
        self.alpha = torch.full((1, volume), alpha, dtype=self.dtype, device=device)
        self.beta = torch.full((1, volume), beta, dtype=self.dtype, device=device)
        self.m0 = torch.full((1, volume), m0, dtype=self.dtype, device=device)
        self.m1 = torch.full((1, volume), m1, dtype=self.dtype, device=device)

        # Initial conditions
        self.x = torch.full((1, volume), x0, dtype=self.dtype, device=device)
        self.y = torch.full((1, volume), y0, dtype=self.dtype, device=device)
        self.z = torch.full((1, volume), z0, dtype=self.dtype, device=device)

    def chua_nonlinear(self, x):
        """Piecewise linear characteristic of the Chua's diode"""
        return self.m1 * x + 0.5 * (self.m0 - self.m1) * (
                torch.abs(x + 1) - torch.abs(x - 1)
        )

    def equations(self, x, y, z, delta):
        """The Chua's system of differential equations"""
        f = self.chua_nonlinear(x)
        dx = self.alpha * (y - x - f) + delta
        dy = x - y + z
        dz = -self.beta * y
        return dx, dy, dz

    def __update_rk4(self, delta):
        """
        The 4th order Runge-Kutta method
        """
        # Step 1: Calculate the coefficients k1
        k1x, k1y, k1z = self.equations(self.x, self.y, self.z, delta)

        # Step 2: Calculate the coefficients k2 (using a half step from k1)
        x_temp = self.x + k1x * self.dt / 2.0
        y_temp = self.y + k1y * self.dt / 2.0
        z_temp = self.z + k1z * self.dt / 2.0
        k2x, k2y, k2z = self.equations(x_temp, y_temp, z_temp, delta)

        # Step 3: Calculate the coefficients k3 (using a half step from k2)
        x_temp = self.x + k2x * self.dt / 2.0
        y_temp = self.y + k2y * self.dt / 2.0
        z_temp = self.z + k2z * self.dt / 2.0
        k3x, k3y, k3z = self.equations(x_temp, y_temp, z_temp, delta)

        # Step 4: Calculate the coefficients k4 (using the full step from k3)
        x_temp = self.x + k3x * self.dt
        y_temp = self.y + k3y * self.dt
        z_temp = self.z + k3z * self.dt
        k4x, k4y, k4z = self.equations(x_temp, y_temp, z_temp, delta)

        # Step 5: Update the states with the correct weights
        self.x += (k1x + 2 * k2x + 2 * k3x + k4x) * self.dt / 6.0
        self.y += (k1y + 2 * k2y + 2 * k3y + k4y) * self.dt / 6.0
        self.z += (k1z + 2 * k2z + 2 * k3z + k4z) * self.dt / 6.0

        return self.x.clone().detach()

    def forward(self, x):
        return x

    def burn_transient(self, transient, disable_tqdm=False):
        for _ in tqdm(range(transient), desc="Skip transient", disable=disable_tqdm):
            self.__update_rk4(
                torch.zeros(
                    self.alpha.size(),
                    dtype=self.dtype,
                    device=self.alpha.device
                )
            )

    def get_oscillation(self, x):
        """
        Purely for access to the Runge-Kurt
        :param x:
        :return:
        """
        x = self.__update_rk4(x)
        return x

    def __call__(self, x, *args, **kwargs):
        x = self.__update_rk4(x)
        x = self.forward(x)
        return x


class Neuromorphic_Oscillator_Chua(Original_Chua_Oscillator):
    """
    Here, in short, it is implemented:
            - axonal activity to block overactive neurons;
            - homeostatic plasticity, in order to smoothly reduce the activity of neurons when they "hang" in one phase;
            - exponential average activity;
            - normalization.
    """

    def __init__(self, epsilon_g=5, epsilon_h=1, decay_memory=100, epsilon_homeostasis_1=6.5, epsilon_homeostasis_2=20.0,
                 epsilon_axonal_activity=0.05, **kwargs):
        super().__init__(**kwargs)
        """            
        epsilon_g: coefficient regulating normalization;
        epsilon_h: coefficient regulating normalization;
        decay_memory: a coefficient that regulates the attenuation of activity memory;
        epsilon_homeostasis: coefficient regulating homeostasis;
        epsilon_axonal_activity: coefficient regulating axonal activity (actively affects DFA);
        dtype: the parameter that corresponds to the type of data we are working on.
        """
        # Calculate how to mathematically express g_k mathematically using epsilon or float16
        self.epsilon_g = epsilon_g
        self.epsilon_h = epsilon_h

        self.active_memory = torch.zeros(size=(1, self.alpha.size(dim=-1)), dtype=self.dtype, device=self.device)
        self.decay_memory = 2 / (1 + decay_memory / self.dt)  # It can be expanded to a random value for each element of the system.
        self.epsilon_homeostasis_1 = epsilon_homeostasis_1
        self.epsilon_homeostasis_2 = epsilon_homeostasis_2
        self.homeostasis_ratio = torch.ones(size=self.alpha.size(), dtype=self.dtype, device=self.device)

        self.epsilon_axonal_activity = epsilon_axonal_activity
        self.axonal_activity_ratio = torch.ones(size=self.alpha.size(), dtype=self.dtype, device=self.device)

    def burn_transient(self, transient, disable_tqdm=False):
        """
        A function for skipping transits.

        :param transient:
        :param disable_tqdm:
        :return:
        """
        for i in tqdm(range(transient), desc="Skip transient", disable=disable_tqdm):
            if i % int(20 / self.dt) == 0:  # We generate a pulse every 20 seconds
                x = torch.zeros(size=(1, self.volume), dtype=self.dtype, device=self.device)
                noise = (torch.rand(size=(1, self.volume),
                                    dtype=self.dtype, device=self.device) * 2 - 1) * 0.1
                x += noise

            else:
                x = torch.zeros(size=(1, self.volume), dtype=self.dtype,
                                device=self.device)
            x = self.__call__(x)

    def __call__(self, x_input: torch.Tensor, *args, **kwargs):
        """
        Sequential function calls. Information passage pipeline.

        :param x: входное значение
        :param args:
        :param kwargs:
        :return: выходное значение x
        """

        x = self.forward(x_input)  # We skip by certain mechanisms, in particular matrix multiplication, which gives over-large values.
        x = self._normalization(x)  # We bring the values to some more or less normal value.
        x = self.get_oscillation(x)  # We produce data oscillation (aka processing)
        x = self._homeostasis(x)  # We evaluate the "fatigue" of a neuron from staying in the same phase
        x_out = self._axonal_activity(x)  # We evaluate the readiness of the axon for the action potential

        return x_out

    def _normalization(self, x):
        """
        This block stabilizes the chaotic attractor to a cyclical one.
        :param x:
        :return:

        Perhaps it should be replaced with an ordinary sigmoid? Otherwise, half of the input signals in the inference will be +100 units.
            No. Not worth it. Experiments have confirmed that raising the exponent to a power of >10 leads to network separation.
            It is better to set up the current system for a smooth descent. There are no degrees in it, which is safe to enter.
        """
        f = self.epsilon_g * torch.sin(torch.pi / (2 * self.epsilon_g) * x)
        g = -x.abs() + self.epsilon_g
        h = (g / (g.abs() + self.epsilon_h) + 1) * 0.5

        x = h * f
        return x

    def _homeostasis(self, x):
        """
        Think about how to implement this homeostasis to control the oscillator itself, and not just the output value.

        :param x:
        :return:
        """
        self.active_memory = self.decay_memory * x + self.active_memory * (1 - self.decay_memory)

        x = x * self.homeostasis_ratio * self.dt
        self.tmp = x.clone().detach()
        self.homeostasis_ratio = ((1 / (torch.e ** ((self.epsilon_homeostasis_1 * self.active_memory) ** 2 - 2 * torch.e) + 1)) ** 4 +
                                  1 / (torch.e ** ((self.epsilon_homeostasis_2 * self.active_memory) ** 2 - 2 * torch.e) + 1))

        self.homeostasis_ratio *= 1

        return x

    def _axonal_activity(self, x):
        """
        This function directly affects the Chua oscillator, namely, the correction of the internal state of x, sharply directing
        it is used if it is outside the acceptable range.

        :param x:
        :return:
        """
        self.x = self.x * self.axonal_activity_ratio  # First, we change and adjust the operation of the oscillator

        # Then we calculate the new correctors for the next step.
        r = (1 / (self.x ** 2 + 1) - 0.5 * self.epsilon_axonal_activity) * self.epsilon_axonal_activity
        self.axonal_activity_ratio = (r / (r.abs() + 1e-3) + 1) * 0.5
        return x


class Neuromorphic_Oscillator_Network(Neuromorphic_Oscillator_Chua):
    def __init__(
            self,
            # Plasticity
            distribution_epsilon_weight=None,
            distribution_epsilon_weight_range=None,
            distribution_decay_activity_dendrites=None,
            distribution_amplitude_ltd=None,
            distribution_amplitude_ltp=None,

            # Apoptosis and Neurogenesis
            distribution_apoptosis_threshold=None,
            distribution_inhibitory_ratio=None,
            distribution_neurogenesis_chance=None,
            distribution_new_connection_strength=None,

            # Oscillator Parameters
            distribution_alpha=None,
            distribution_beta=None,
            distribution_m0=None,
            distribution_m1=None,

            transient=4800,
            **kwargs):
        super().__init__(**kwargs)

        # ================== INITIALIZATION ================= #
        """
        This is point control. Point-based - because it is possible to set up into just separate groups. 
        synapses/neurons, and up to one specific synapse/neuron. Here, in this structure:
         [
                {
                "start_X": 0, is the initial X coordinate
                    "end_X": 10, is the final X coordinate
                    "start_Y": 0, is the initial Y coordinate
                    "end_Y": 13, is the final Y coordinate
                    "start_value": 10.2, is the initial value of generation
                    "end_value": 10.8 - The final value of generation
                },
                {
                    "start_X": 3, - Yes, they can overlap for a more complex "relief"
                    "end_X": 20,
                    "start_Y": 15, - Yes, they can be the same to adjust the point
                    "end_Y": 15,
                    "start_value": -5, - Yes, they can also be the same here to fill in a specific number
                    "end_value": -5
                }
        ]

        For a one-dimensional array, "start_Y" and "end_Y" simply disappear. 

        ToDo:
            - Can I become insensitive to this in the future?..
        """

        # Plasticity
        if distribution_epsilon_weight is None:
            distribution_epsilon_weight = [
                {
                    "start_X": 0,
                    "end_X": self.volume,
                    "start_Y": 0,
                    "end_Y": self.volume,
                    "start_value": 0.3,
                    "end_value": 0.3
                }
            ]
        if distribution_epsilon_weight_range is None:
            distribution_epsilon_weight_range = [
                {
                    "start_X": 0,
                    "end_X": self.volume,
                    "start_Y": 0,
                    "end_Y": self.volume,
                    "start_value": 1,
                    "end_value": 1
                }
            ]
        if distribution_decay_activity_dendrites is None:
            distribution_decay_activity_dendrites = [
                {
                    "start_X": 0,
                    "end_X": self.volume,
                    "start_Y": 0,
                    "end_Y": self.volume,
                    "start_value": 10,
                    "end_value": 10
                }
            ]
        if distribution_amplitude_ltd is None:
            distribution_amplitude_ltd = [
                {
                    "start_X": 0,
                    "end_X": self.volume,
                    "start_Y": 0,
                    "end_Y": self.volume,
                    "start_value": 0.5,
                    "end_value": 0.5
                }
            ]
        if distribution_amplitude_ltp is None:
            distribution_amplitude_ltp = [
                {
                    "start_X": 0,
                    "end_X": self.volume,
                    "start_Y": 0,
                    "end_Y": self.volume,
                    "start_value": 0.1,
                    "end_value": 0.1
                }
            ]

        # Neurogenesis and apoptosis
        if distribution_apoptosis_threshold is None:
            distribution_apoptosis_threshold = [
                {
                    "start_X": 0,
                    "end_X": self.volume,
                    "start_Y": 0,
                    "end_Y": self.volume,
                    "start_value": 1e-3,
                    "end_value": 1e-3
                }
            ]
        if distribution_inhibitory_ratio is None:
            distribution_inhibitory_ratio = [
                {
                    "start_X": 0,
                    "end_X": self.volume,
                    "start_Y": 0,
                    "end_Y": self.volume,
                    "start_value": 0.5,
                    "end_value": 0.5
                }
            ]
        if distribution_neurogenesis_chance is None:
            distribution_neurogenesis_chance = [
                {
                    "start_X": 0,
                    "end_X": self.volume,
                    "start_Y": 0,
                    "end_Y": self.volume,
                    "start_value": 1 * 1e-4,
                    "end_value": 1 * 1e-4
                }
            ]
        if distribution_new_connection_strength is None:
            distribution_new_connection_strength = [
                {
                    "start_X": 0,
                    "end_X": self.volume,
                    "start_Y": 0,
                    "end_Y": self.volume,
                    "start_value": 6 * 1e-2,
                    "end_value": 6 * 1e-2
                }
            ]

        # Oscillator Parameters
        if distribution_alpha is None:
            distribution_alpha = [
                {
                    "start_X": 0,
                    "end_X": self.volume,
                    "start_value": 10.2,
                    "end_value": 10.8
                }
            ]
        if distribution_beta is None:
            distribution_beta = [
                {
                    "start_X": 0,
                    "end_X": self.volume,
                    "start_value": -4e-4,
                    "end_value": 4e-4
                }
            ]
        if distribution_m0 is None:
            distribution_m0 = [
                {
                    "start_X": 0,
                    "end_X": self.volume,
                    "start_value": -0.2,
                    "end_value": 0.2
                }
            ]
        if distribution_m1 is None:
            distribution_m1 = [
                {
                    "start_X": 0,
                    "end_X": self.volume,
                    "start_value": -0.2,
                    "end_value": 0.2
                }
            ]
        # ================================================== #

        # ====== CREATING A MATRIX OF SYNAPTIC WEIGHTS ===== #
        self.weight = torch.zeros(size=(self.volume, self.volume), dtype=self.dtype, device=self.device)
        # Kahan compensation accumulator for _plasticity: collects the part of each
        # small weight update that is lost to floating-point rounding, so that LTP
        # growth does not freeze on the fp16/fp8 grid.
        self.kahan_c = torch.zeros_like(self.weight)
        # ================================================== #

        # =================== PLASTICITY =================== #
        self.epsilon_weight = torch.zeros_like(input=self.weight, dtype=self.dtype, device=self.device)
        self.epsilon_weight_range = torch.zeros_like(input=self.weight, dtype=self.dtype, device=self.device)
        self.decay_activity_dendrites = torch.zeros_like(input=self.weight, dtype=self.dtype, device=self.device)
        self.amplitude_ltd = torch.zeros_like(input=self.weight, dtype=self.dtype, device=self.device)
        self.amplitude_ltp = torch.zeros_like(input=self.weight, dtype=self.dtype, device=self.device)
        self.ema_activity_dendrites = torch.zeros(size=(1, self.alpha.size(dim=-1)), dtype=self.dtype,
                                                  device=self.device)

        distribution_epsilon_weight = self.__standardize_distribution_2d(distribution_epsilon_weight)
        distribution_epsilon_weight_range = self.__standardize_distribution_2d(distribution_epsilon_weight_range)
        distribution_decay_activity_dendrites = self.__standardize_distribution_2d(
            distribution_decay_activity_dendrites)
        distribution_amplitude_ltd = self.__standardize_distribution_2d(distribution_amplitude_ltd)
        distribution_amplitude_ltp = self.__standardize_distribution_2d(distribution_amplitude_ltp)

        self.__apply_distribution_2d(distribution_epsilon_weight, self.epsilon_weight)
        self.__apply_distribution_2d(distribution_epsilon_weight_range, self.epsilon_weight_range)
        self.__apply_distribution_2d(distribution_decay_activity_dendrites, self.decay_activity_dendrites)
        self.__apply_distribution_2d(distribution_amplitude_ltd, self.amplitude_ltd)
        self.__apply_distribution_2d(distribution_amplitude_ltp, self.amplitude_ltp)

        self.decay_activity_dendrites = 2 / (
                    1 + self.decay_activity_dendrites / self.dt)  # It can be expanded to a random value for each element of the system.
        # ================================================== #

        # ====== SYNAPSE DEGENERATION AND NEUROGENESIS ===== #
        self.apoptosis_threshold = torch.zeros_like(input=self.weight, dtype=self.dtype, device=self.device)
        self.inhibitory_ratio = torch.zeros_like(input=self.weight, dtype=self.dtype, device=self.device)
        self.neurogenesis_chance = torch.zeros_like(input=self.weight, dtype=self.dtype, device=self.device)
        self.new_connection_strength = torch.zeros_like(input=self.weight, dtype=self.dtype, device=self.device)

        distribution_apoptosis_threshold = self.__standardize_distribution_2d(distribution_apoptosis_threshold)
        distribution_inhibitory_ratio = self.__standardize_distribution_2d(distribution_inhibitory_ratio)
        distribution_neurogenesis_chance = self.__standardize_distribution_2d(distribution_neurogenesis_chance)
        distribution_new_connection_strength = self.__standardize_distribution_2d(distribution_new_connection_strength)

        self.__apply_distribution_2d(distribution_apoptosis_threshold, self.apoptosis_threshold)
        self.__apply_distribution_2d(distribution_inhibitory_ratio, self.inhibitory_ratio)
        self.__apply_distribution_2d(distribution_neurogenesis_chance, self.neurogenesis_chance)
        self.__apply_distribution_2d(distribution_new_connection_strength, self.new_connection_strength)
        # ================================================== #

        # =============== INTERNAL CONDITION =============== #
        self.x_inter_weight = torch.zeros(size=(1, self.alpha.size(dim=-1)), dtype=self.dtype, device=self.device)

        self.alpha = torch.zeros_like(self.alpha, dtype=self.dtype, device=self.device)

        distribution_alpha = self.__standardize_distribution_1d(distributions=distribution_alpha)
        distribution_beta = self.__standardize_distribution_1d(distributions=distribution_beta)
        distribution_m0 = self.__standardize_distribution_1d(distributions=distribution_m0)
        distribution_m1 = self.__standardize_distribution_1d(distributions=distribution_m1)

        self.alpha = self.__apply_distribution_1d(distributions=distribution_alpha, value=self.alpha)
        self.beta = self.__apply_distribution_1d(distributions=distribution_beta, value=self.beta)
        self.m0 = self.__apply_distribution_1d(distributions=distribution_m0, value=self.m0)
        self.m1 = self.__apply_distribution_1d(distributions=distribution_m1, value=self.m1)
        # ================================================== #

    def forward(self, x_input):
        """
        An important clarification is that the signal is parallelized in this block, since the pulse is not only
        it is processed, but it is also calculated in parallel.
        Another clarification is that there is also an internal state of the network. That is, not only does the influence of the oscillator persist
        on himself, but also the oscillator on the oscillator. This decision is highly controversial.

        Yes, it was possible by integrating through diffraction, but, c'mon, it's already a complex system, and with this we will generally lose in
        performance

        :param x_input: Input signal
        :return x_out: Output signal
        """
        self.x_inter_weight += x_input
        # self.x_inter_weight = self._normalization(self.x_inter_weight)
        x_out = self.x_inter_weight @ self.weight  # Calculating the output signal
        x_out = self._normalization(x_out)

        self._plasticity(self.x_inter_weight)  # Updating weights
        self._apoptosis()
        self._neurogenesis()
        self.x_inter_weight = x_out
        # print((self.weight != 0.).sum())
        return x_out

    def _plasticity(self, x):
        """
        Изменяет веса, имитируя LTP/LTD

        :param x: начальные входные данные
        :return:
        """
        def h(x: torch.Tensor) -> torch.Tensor:
            return -torch.pow(x, 2) + 1.5 * torch.e

        def _sig(h_arg):
            return torch.sigmoid(h(h_arg) ** 3) ** 0.1

        # We get the information flow through the dendrites and find the moving average of activity
        # An information flow shows how a signal had been spreading into a net
        self.information_flow = self.weight * x.T

        # We determine the change in weights
        s1 = _sig(1 / self.epsilon_weight * self.information_flow)
        s2 = _sig(1 / (self.epsilon_weight_range * self.epsilon_weight) * self.information_flow)

        self.inc_weight = self.amplitude_ltp * (1 - s1) - self.amplitude_ltd * s2

        # Kahan-compensated update (branch-free, portable to C): the part of each
        # step lost to rounding is accumulated in kahan_c until it is large enough
        # to move the weight on the floating-point grid. Without it, LTP growth
        # freezes in fp16 at W* = 2^ceil(log2(2048*inc*dt)) (32 for A_ltp=0.9, dt=0.01).
        # Don't forget about the synapse sign!
        step = self.inc_weight * self.weight / (
                self.weight.abs() + 1e-3) * self.dt
        y = step - self.kahan_c
        t = self.weight + y
        self.kahan_c = (t - self.weight) - y
        self.weight = t

        # It is a recommendation by Salamandra
        # modulation = 1.0 - torch.tanh(error.abs())  # от 1 (error=0) до 0 (error=inf)
        # self.weight += self.inc_weight * modulation * self.weight / (self.weight.abs() + 1e-3) * self.dt

    def _apoptosis(self):
        mask = (self.weight.abs() > self.apoptosis_threshold).to(dtype=self.weight.dtype, device=self.device)
        self.weight = self.weight * mask

    def _neurogenesis(self):
        # We determine which neurons will be created
        new_connection = (torch.rand(size=self.weight.size(), dtype=self.weight.dtype,
                                     device=self.device) < self.neurogenesis_chance).to(dtype=self.weight.dtype)

        # We determine which of them will be braking
        new_connection *= ((torch.rand(size=self.weight.size(), dtype=self.weight.dtype,
                                       device=self.device) >= self.inhibitory_ratio).to(
            dtype=self.weight.dtype) * 2 - 1)

        # Scaling the power of communication
        new_connection *= self.new_connection_strength

        # We find free connections in the current matrix
        new_connection = new_connection * (self.weight == 0)

        # Adding to the existing matrix
        self.weight += new_connection

    def __standardize_distribution_1d(self, distributions):
        standard_distributions = []
        for distribution in distributions:
            standard_distributions.append(
                {
                    "start_X": min(distribution["start_X"], self.volume),
                    "end_X": min(distribution["end_X"], self.volume),
                    "start_value": distribution["start_value"],
                    "end_value": distribution["end_value"]
                }
            )
        return standard_distributions

    def __apply_distribution_1d(self, distributions, value):
        for distribution in distributions:
            value[:, distribution["start_X"]:distribution["end_X"]] += torch.rand(
                size=(1, distribution["end_X"] - distribution["start_X"]), dtype=value.dtype, device=self.device
            ) * (distribution["end_value"] - distribution["start_value"]) + distribution["start_value"]

        return value

    def __standardize_distribution_2d(self, distributions):
        standard_distributions = []
        for distribution in distributions:
            standard_distributions.append(
                {
                    "start_X": int(min(distribution["start_X"], self.volume)),
                    "end_X": int(min(distribution["end_X"], self.volume)),
                    "start_Y": int(min(distribution["start_Y"], self.volume)),
                    "end_Y": int(min(distribution["end_Y"], self.volume)),
                    "start_value": distribution["start_value"],
                    "end_value": distribution["end_value"]
                }
            )
        return standard_distributions

    def __apply_distribution_2d(self, distributions, value):
        for distribution in distributions:
            value[
            distribution["start_Y"]:distribution["end_Y"], distribution["start_X"]:distribution["end_X"]
            ] += torch.rand(
                size=(distribution["end_Y"] - distribution["start_Y"], distribution["end_X"] - distribution["start_X"]),
                dtype=value.dtype, device=self.device
            ) * (distribution["end_value"] - distribution["start_value"]) + distribution["start_value"]

        return value

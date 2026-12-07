# translated by big gpt 12-7-26

import cupy as np

class DVS:
    PI = 3.14156
    LN10 = 2.30258509

    run_seed = 1

    thresh_sigma = 0.05
    ideal_pos_thresh = 0.2
    ideal_neg_thresh = 0.2

    do_leaking = True
    noise_rate_cov_decades = 0.1

    event_count_scale = 100
    dt_secs = 0.01
    tau_on = 0.005
    tau_off = 0.010

    leak_rate_hz = 0.01
    leak_jitter_fraction = 0.1

    add_photo_and_shot_noise = True
    photo_noise_target_ba = 0.1
    photo_noise_cutoff_hz = 10.0

    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.frame = 0

        # Channels: reference, filtered log intensity,
        # photoreceptor noise, packed event output.
        self.state = np.zeros((height, width, 4), dtype=np.float32)

        self.y, self.x = np.indices(
            (height, width), dtype=np.uint32
        )

    @staticmethod
    def pcg4d(v):
        v *= np.uint32(1664525)
        v += np.uint32(1013904223)

        x, y, z, w = np.moveaxis(v, -1, 0)

        x += y * w
        y += z * x
        z += x * y
        w += y * z

        v ^= v >> np.uint32(16)

        x += y * w
        y += z * x
        z += x * y
        w += y * z

        return v

    @classmethod
    def rand(cls, seed):
        return (
            cls.pcg4d(seed)[..., 0].astype(np.float32)
            / np.float32(0xFFFFFFFF)
        )

    @staticmethod
    def coord2seed(x, y):
        return np.stack([
            x,
            y,
            x ^ y,
            x * np.uint32(1664525)
            + y * np.uint32(1013904223),
        ], axis=-1)

    def seededcoord2seed(self, seed):
        x, y = self.x, self.y

        def u32(value):
            return np.uint32(value & 0xFFFFFFFF)

        return np.stack([
            x ^ u32(seed * 0x9E3779B9),
            y ^ u32(seed * 0xBB67AE85),
            (x ^ y) ^ u32(seed * 0x3C6EF372),
            x * np.uint32(1664525)
            + y * np.uint32(1013904223)
            + u32(seed * 0xA54FF53A),
        ], axis=-1)

    def box_muller_random_normal(self, seed):
        u1 = np.maximum(self.rand(seed), 1e-7)
        u2 = self.rand(seed)

        return (
            np.sqrt(-2.0 * np.log(u1))
            * np.cos(2.0 * self.PI * u2)
        )

    def variable_thresh_and_leak(self):
        seed = self.seededcoord2seed(self.run_seed)

        pos = (
            self.ideal_pos_thresh
            + self.thresh_sigma
            * self.box_muller_random_normal(seed)
        )

        neg = (
            self.ideal_neg_thresh
            + self.thresh_sigma
            * self.box_muller_random_normal(seed)
        )

        pos = np.maximum(pos, 0.01)
        neg = np.maximum(neg, 0.01)

        if self.do_leaking:
            noise_rate = np.exp(
                self.LN10
                * self.noise_rate_cov_decades
                * self.box_muller_random_normal(seed)
            )
        else:
            noise_rate = np.zeros_like(pos)

        return np.stack([
            pos,
            neg,
            noise_rate,
            np.zeros_like(pos),
        ], axis=-1)

    @staticmethod
    def luma(col):
        return np.sum(
            np.maximum(col[..., :3], 0.0)
            * np.array(
                [0.2126, 0.7152, 0.0722],
                dtype=np.float32,
            ),
            axis=-1,
        )

    def leak_current(self, seed, thresh_noise_rate):
        rand = self.box_muller_random_normal(seed)

        cur_leak_rate = (
            self.leak_rate_hz
            * thresh_noise_rate[..., 2]
            * (1.0 - self.leak_jitter_fraction * rand)
        )

        return (
            self.dt_secs
            * cur_leak_rate
            * thresh_noise_rate[..., 0]
        )

    @staticmethod
    def approximate_voltage(fps, target_ba):
        lba = np.log10(target_ba)
        lfps = np.log10(fps)

        return (
            0.04725155
            + 0.00274859 * lba
            + 0.00788103 * lfps
            + 0.00955851 * lba * lfps
        )

    def photoreceptor_noise(self, seed, cur_photo_noise):
        if not self.add_photo_and_shot_noise:
            return np.zeros_like(cur_photo_noise)

        voltage = self.approximate_voltage(
            60.0, self.photo_noise_target_ba
        )

        noise = (
            voltage * self.box_muller_random_normal(seed)
        )

        tau = 1.0 / (
            2.0 * self.PI * self.photo_noise_cutoff_hz
        )

        eps = 1.0 - np.exp(-self.dt_secs / tau)

        return (
            cur_photo_noise * (1.0 - eps)
            + noise * eps
        )

    def update(self, col):
        col = np.asarray(col, dtype=np.float32)

        if (
            col.ndim != 3
            or col.shape[:2] != (self.height, self.width)
            or col.shape[-1] not in (3, 4)
        ):
            raise ValueError("Expected an H x W x 3/4 image")

        # Current logarithmic intensity.
        I = self.luma(col)
        L = np.log(np.maximum(I, 1e-4))

        if self.frame == 0:
            self.state[..., 0] = L
            self.state[..., 1] = L
            self.state[..., 2:] = 0.0

            self.frame += 1
            return self.state

        seed = self.seededcoord2seed(self.frame)

        ref = self.state[..., 0]
        Lf = self.state[..., 1]
        cur_photo_noise = self.state[..., 2]

        # Asymmetric low-pass filter.
        tau = np.where(
            L > Lf, self.tau_on, self.tau_off
        ).astype(np.float32)

        alpha = 1.0 - np.exp(-self.dt_secs / tau)

        Lf += alpha * (L - Lf)

        # Threshold variation and leakage.
        thresh_noise_rate = self.variable_thresh_and_leak()
        leak = self.leak_current(seed, thresh_noise_rate)

        ref -= leak

        # Photoreceptor noise.
        photo_noise = self.photoreceptor_noise(
            seed, cur_photo_noise
        )

        Lf += photo_noise

        # Comparator.
        diff = Lf - ref
        on = diff > 0.0

        polarity = np.where(
            on, 1.0, -1.0
        ).astype(np.float32)

        contrast_threshold = np.where(
            on,
            thresh_noise_rate[..., 0],
            thresh_noise_rate[..., 1],
        )

        num_events = np.floor(
            polarity * diff / contrast_threshold
        )

        # Pack polarity, event count, and intensity difference.
        packout = (
            np.sign(num_events)
            * polarity
            * (
                num_events * self.event_count_scale
                + np.abs(diff)
            )
        )

        # Update persistent state in place.
        ref += polarity * num_events * contrast_threshold

        self.state[..., 2] = photo_noise
        self.state[..., 3] = packout

        self.frame += 1

        return self.state

    @property
    def packed_events(self):
        return self.state[..., 3]

    @property
    def events(self):
        packed = self.packed_events

        return (
            np.sign(packed)
            * np.floor(np.abs(packed) / self.event_count_scale)
        ).astype(np.int32)

    def reset(self):
        self.state.fill(0.0)
        self.frame = 0
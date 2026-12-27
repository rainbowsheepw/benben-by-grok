"""笨笨 v0.4 自写 NumPy CNN（PyTorch CPU 因网络无法下载的替代）。

结构：输入 48×48×5（RGB + 蓝色掩码 + 绿色掩码，掩码为经典颜色
分割先验，如实披露）-> Conv16(5×5,s2) -> Pool -> Conv32(3×3) ->
Pool -> Conv32(3×3) -> FC128 -> 输出 5（cube xyz + target xy）。
im2col 卷积 + 手写反向传播 + Adam。
"""
import numpy as np


def im2col(x, kh, kw, stride, pad):
    n, c, h, w = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    oh = (h + 2 * pad - kh) // stride + 1
    ow = (w + 2 * pad - kw) // stride + 1
    cols = np.empty((n, c, kh, kw, oh, ow), dtype=x.dtype)
    for i in range(kh):
        for j in range(kw):
            cols[:, :, i, j] = xp[:, :, i:i + stride * oh:stride,
                                  j:j + stride * ow:stride]
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(n * oh * ow, c * kh * kw), oh, ow


def col2im(dcols, x_shape, kh, kw, stride, pad):
    n, c, h, w = x_shape
    oh = (h + 2 * pad - kh) // stride + 1
    ow = (w + 2 * pad - kw) // stride + 1
    d = dcols.reshape(n, oh, ow, c, kh, kw).transpose(0, 3, 4, 5, 1, 2)
    dxp = np.zeros((n, c, h + 2 * pad, w + 2 * pad), dtype=dcols.dtype)
    for i in range(kh):
        for j in range(kw):
            dxp[:, :, i:i + stride * oh:stride, j:j + stride * ow:stride] += d[:, :, i, j]
    return dxp[:, :, pad:pad + h, pad:pad + w] if pad else dxp


class Conv:
    def __init__(self, cin, cout, k, stride=1, pad=0, rng=None):
        rng = rng or np.random.default_rng(0)
        scale = np.sqrt(2.0 / (cin * k * k))
        self.W = rng.normal(0, scale, (cout, cin * k * k)).astype(np.float32)
        self.b = np.zeros(cout, dtype=np.float32)
        self.k, self.stride, self.pad = k, stride, pad
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x):
        self.x_shape = x.shape
        cols, oh, ow = im2col(x, self.k, self.k, self.stride, self.pad)
        self.cols = cols
        out = cols @ self.W.T + self.b
        return out.reshape(x.shape[0], oh, ow, -1).transpose(0, 3, 1, 2)

    def backward(self, dout):
        n, cout, oh, ow = dout.shape
        d = dout.transpose(0, 2, 3, 1).reshape(n * oh * ow, cout)
        self.dW = d.T @ self.cols
        self.db = d.sum(axis=0)
        dcols = d @ self.W
        return col2im(dcols, self.x_shape, self.k, self.k, self.stride, self.pad)


class MaxPool2:
    def forward(self, x):
        n, c, h, w = x.shape
        self.x_shape = x.shape
        xr = x.reshape(n, c, h // 2, 2, w // 2, 2).transpose(0, 1, 2, 4, 3, 5)
        xr = xr.reshape(n, c, h // 2, w // 2, 4)
        self.argmax = xr.argmax(axis=4)
        return xr.max(axis=4)

    def backward(self, dout):
        n, c, h, w = self.x_shape
        dxr = np.zeros((n, c, h // 2, w // 2, 4), dtype=dout.dtype)
        for a in range(4):
            dxr[..., a] = dout * (self.argmax == a)
        dx = dxr.reshape(n, c, h // 2, w // 2, 2, 2).transpose(0, 1, 2, 4, 3, 5)
        return dx.reshape(n, c, h, w)


class FC:
    def __init__(self, din, dout, rng=None):
        rng = rng or np.random.default_rng(0)
        self.W = rng.normal(0, np.sqrt(2.0 / din), (din, dout)).astype(np.float32)
        self.b = np.zeros(dout, dtype=np.float32)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dout):
        self.dW = self.x.T @ dout
        self.db = dout.sum(axis=0)
        return dout @ self.W.T


def relu(x):
    return np.maximum(x, 0)


class VisionCNN:
    """48×48×5 -> 5。"""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.conv1 = Conv(5, 16, 5, stride=2, pad=2, rng=rng)   # 48->24
        self.pool1 = MaxPool2()                                  # 24->12
        self.conv2 = Conv(16, 32, 3, stride=1, pad=1, rng=rng)  # 12->12
        self.pool2 = MaxPool2()                                  # 12->6
        self.conv3 = Conv(32, 32, 3, stride=1, pad=1, rng=rng)  # 6->6
        self.fc1 = FC(32 * 6 * 6, 128, rng=rng)
        self.fc2 = FC(128, 5, rng=rng)
        self.layers = [self.conv1, self.conv2, self.conv3, self.fc1, self.fc2]

    def forward(self, x):
        h = relu(self.conv1.forward(x))
        self.mask1 = h > 0
        h = self.pool1.forward(h)
        h = relu(self.conv2.forward(h))
        self.mask2 = h > 0
        h = self.pool2.forward(h)
        h = relu(self.conv3.forward(h))
        self.mask3 = h > 0
        self.flat_shape = h.shape
        h = h.reshape(x.shape[0], -1)
        h = relu(self.fc1.forward(h))
        self.mask4 = h > 0
        return self.fc2.forward(h)

    def backward(self, dout):
        d = self.fc2.backward(dout)
        d = d * self.mask4
        d = self.fc1.backward(d)
        d = d.reshape(self.flat_shape) * self.mask3
        d = self.conv3.backward(d)
        d = self.pool2.backward(d) * self.mask2
        d = self.conv2.backward(d)
        d = self.pool1.backward(d) * self.mask1
        self.conv1.backward(d)

    def params(self):
        ps = []
        for layer in self.layers:
            ps.append((layer.W, layer.dW))
            ps.append((layer.b, layer.db))
        return ps

    def state_dict(self):
        return [(layer.W.copy(), layer.b.copy()) for layer in self.layers]

    def load_state_dict(self, sd):
        for layer, (W, b) in zip(self.layers, sd):
            layer.W, layer.b = W.copy(), b.copy()


class Adam:
    def __init__(self, params, lr=1e-3, wd=1e-4):
        self.params = params
        self.lr, self.wd = lr, wd
        self.m = [np.zeros_like(p) for p, _ in params]
        self.v = [np.zeros_like(p) for p, _ in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        for i, ((p, _), g) in enumerate(zip(self.params, grads)):
            g = g + self.wd * p
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh = self.m[i] / (1 - 0.9 ** self.t)
            vh = self.v[i] / (1 - 0.999 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + 1e-8)

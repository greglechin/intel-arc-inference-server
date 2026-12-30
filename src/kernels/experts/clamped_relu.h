// experts/clamped_relu.h - relu(C tanh(x / C))^2 for C = 16, in steps the host computes to the same bits (fma, one division
// and rint, all correctly rounded): Cephes' tanhf, whose exponential is a power of two times a polynomial.
#ifndef B70_CLAMPED_RELU_H
#define B70_CLAMPED_RELU_H

inline float clamped_tanh(float x) {   // 16 tanh(x / 16) for x > 0, else 0
  if (!(x > 0.0f)) return 0.0f;
  const float t = x * 0.0625f;
  if (t < 0.625f) {
    const float z = t * t;
    float p = fma(-5.70498872745e-3f, z, 2.06390887954e-2f);
    p = fma(p, z, -5.37397155531e-2f);
    p = fma(p, z, 1.33314422036e-1f);
    p = fma(p, z, -3.33332819422e-1f);
    return fma(p * z, t, t) * 16.0f;
  }
  if (t > 9.0f) return 16.0f;
  // 1 - 2 / (exp(2 t) + 1)
  const float d = 2.0f * t, n = rint(d * 1.44269504f);
  float r = fma(n, -0.693145752f, d);
  r = fma(n, -1.42860677e-6f, r);
  float e = fma(1.98527618e-4f, r, 1.39304355e-3f);
  e = fma(e, r, 8.33336078e-3f);
  e = fma(e, r, 4.16664854e-2f);
  e = fma(e, r, 0.166666672f);
  e = fma(e, r, 0.5f);
  e = fma(e, r, 1.0f);
  e = fma(e, r, 1.0f);
  e = e * as_float(((uint)((int)n + 127)) << 23);
  return (1.0f - 2.0f / (e + 1.0f)) * 16.0f;
}

#endif

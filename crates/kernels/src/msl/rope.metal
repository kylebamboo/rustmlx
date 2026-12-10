// Rotary position embedding (rotation only). Twin of reference::rope::rotate.
// x is row-major [rows, T, D]; cos/sin are f32 tables [T, dims/2] computed on the host
// (owned f64 trig, identical on every OS). For each pair (x1, x2) with (c, s):
//   y1 = x1*c - x2*s,  y2 = x2*c + x1*s   (contraction off: every product rounded)
// Pairs: (i, i + dims/2) split-half, or (2i, 2i+1) traditional. Features >= dims pass through.

template <typename T>
[[kernel]] void rope(device const typename T::bits* x [[buffer(0)]],
                     device typename T::bits*       y [[buffer(1)]],
                     device const float*         cosb [[buffer(2)]],
                     device const float*         sinb [[buffer(3)]],
                     constant uint&                tn [[buffer(4)]],
                     constant uint&                 d [[buffer(5)]],
                     constant uint&              dims [[buffer(6)]],
                     constant uint&              trad [[buffer(7)]],
                     constant uint&                 n [[buffer(8)]],
                     constant uint&             x_off [[buffer(9)]],
                     constant uint&             c_off [[buffer(10)]],
                     constant uint&             s_off [[buffer(11)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    uint dd = i % d;
    float xv = T::load(x[x_off + i]);
    if (dd >= dims) { y[i] = T::store(xv); return; }
    uint t = (i / d) % tn;
    uint half_ = dims / 2;
    uint j, partner;
    bool first;
    if (trad != 0) { j = dd / 2; first = (dd % 2) == 0; partner = first ? dd + 1 : dd - 1; }
    else { first = dd < half_; j = first ? dd : dd - half_; partner = first ? dd + half_ : dd - half_; }
    float c = cosb[c_off + t * half_ + j];
    float s = sinb[s_off + t * half_ + j];
    float xp = T::load(x[x_off + i - dd + partner]);
    y[i] = T::store(first ? (xv * c - xp * s) : (xv * c + xp * s));
}

RX_INSTANTIATE("rope_f32", rope, RxF32)
RX_INSTANTIATE("rope_f16", rope, RxF16)
RX_INSTANTIATE("rope_bf16", rope, RxBF16)

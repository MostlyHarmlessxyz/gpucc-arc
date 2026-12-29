// The representation, including signed zero, is the result of each case.
extern int printf(const char *, ...);

typedef union { float value; unsigned bits; } Float;
typedef union { double value; unsigned long bits; } Double;

static float globals[] = {
    0.0f, -0.0f, 0x1p-149f, 0x1.fffffep127f,
    1.000000059604644775390625f,
    1.00000005960464477539062500000000000001f,
    (16777216.f + 1.f) - 16777216.f, 1 ? 16777217 : 1.f
};

static double values[] = {
    0.0, -0.0, 0x1p-1074, 0x1.fffffffffffffp1023,
    2.2250738585072014e-308, 1.0 / 10.0, 1 / 2 + .25,
    1.f / 10.f, (double)(float)16777217, (double)0xffffffffffffffffULL
};

int main(void) {
    static float local[] = {
        -0.f, 0x1p-149f, 1.00000005960464477539062500000000000001f,
        (16777216.f + 1.f) - 16777216.f, 0 ? 1.f : 16777217
    };
    Float f;
    Double d;
    for (int i = 0; i < (int)(sizeof(globals) / sizeof(float)); ++i) {
        f.value = globals[i];
        printf("%08x\n", f.bits);
    }
    for (int i = 0; i < (int)(sizeof(values) / sizeof(double)); ++i) {
        d.value = values[i];
        printf("%016lx\n", d.bits);
    }
    for (int i = 0; i < (int)(sizeof(local) / sizeof(float)); ++i) {
        f.value = local[i];
        printf("%08x\n", f.bits);
    }
    return 0;
}

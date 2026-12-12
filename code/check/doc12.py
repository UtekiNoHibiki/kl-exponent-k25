# doc12.py z doctor|restore: 7 Dec 2026. As doctor.js, in place: one stored word lowered by 1024 steps (x 0.5); the three old bytes are kept in doc12.old.
import struct, sys
z, how = sys.argv[1:3]
with open(z, 'r+b') as f:
    h = struct.unpack('<12Q', f.read(96)); ns, FB, na = h[4], h[5], h[8]; off = 96 + 4 * (1 << FB) + (na * 2 + 7) // 8 * 8
    f.seek(0, 2); assert h[0] == 0x6132314c4b5a and off + ns // 2 * 3 == f.tell(), 'not a whole z12a file'
    if how == 'restore':
        p, b = open('doc12.old').read().split(); f.seek(int(p)); f.write(bytes.fromhex(b)); print('restored at byte', p)
    else:
        t = ns // 4; f.seek(off + 3 * t); B = f.read(3 << 20)
        for i in range(0, len(B), 3):
            w = B[i] | B[i + 1] << 8 | B[i + 2] << 16; L = w & 4095
            if L >= 1024:
                n = w - 1024; p = off + 3 * t + i; open('doc12.old', 'w').write('%d %s' % (p, B[i:i + 3].hex()))
                f.seek(p); f.write(bytes([n & 255, n >> 8 & 255, n >> 16])); print('doctored pair', t + i // 3, 'L', L, '->', L - 1024); break
        else: sys.exit('no word to lower')

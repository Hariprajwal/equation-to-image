// ============================================================================
// Procedural Mathematical Landscape Shader (Shadertoy-Compatible GLSL)
// Faithful educational implementation of Iñigo Quilez's techniques from:
//   "I painted a Landscape with Mathematics" (YouTube: BFld4EBO2RE / Shadertoy: 4ttSWf)
// Paste directly into https://www.shadertoy.com/new
// ============================================================================

// [02:26] Deterministic vertex hash from integer tile coordinates (I, J)
float hash21(vec2 p) {
    vec2 f = fract(p / 3.14159265359) * 50.0;
    return fract(f.x * f.y * (f.x + f.y));
}

float hash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.zyx + 33.33);
    return fract((p.x + p.y) * p.z);
}

// [01:37] Piecewise C1 cubic-Hermite value noise returning (value, dN/dx, dN/dz)
// Smoothstep derivatives vanish along tile borders so neighboring tiles connect C1-smoothly.
vec3 noised(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);

    vec2 u  = f * f * (3.0 - 2.0 * f);
    vec2 du = 6.0 * f * (1.0 - f);

    float a = hash21(i + vec2(0.0, 0.0));
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));

    float k0 = a;
    float k1 = b - a;
    float k2 = c - a;
    float k3 = a - b - c + d;

    float val = k0 + k1 * u.x + k2 * u.y + k3 * u.x * u.y;
    vec2 grad = du * vec2(k1 + k3 * u.y, k2 + k3 * u.x);
    return vec3(val, grad);
}

float noise3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(mix(hash31(i + vec3(0,0,0)), hash31(i + vec3(1,0,0)), u.x),
            mix(hash31(i + vec3(0,1,0)), hash31(i + vec3(1,1,0)), u.x), u.y),
        mix(mix(hash31(i + vec3(0,0,1)), hash31(i + vec3(1,0,1)), u.x),
            mix(hash31(i + vec3(0,1,1)), hash31(i + vec3(1,1,1)), u.x), u.y),
        u.z
    );
}

// [04:55] Pythagorean triple (3, 4, 5) rotation matrix — zero sin/cos cost!
const mat2 ROT_345 = mat2(0.8, -0.6, 0.6, 0.8);

// [04:12 & 11:50] Fractal terrain FBM + analytical chain-rule cliff sculpting
// Returns vec3(height, dh/dx, dh/dz)
vec3 terrainFBM(vec2 x, int octaves) {
    float h = 0.0;
    vec2  grad = vec2(0.0);
    float amp = 0.5;
    vec2  p = x / 18.0;
    mat2  M = mat2(1.0, 0.0, 0.0, 1.0);

    for (int i = 0; i < 8; i++) {
        if (i >= octaves) break;
        vec3 n = noised(p);
        h += amp * (n.x - 0.5);
        grad += amp * (transpose(M) * n.yz) / 18.0;
        p = 2.0 * (ROT_345 * p);
        M = 2.0 * ROT_345 * M;
        amp *= 0.5;
    }

    float height = 14.0 * h;
    vec2  dh = 14.0 * grad;

    // [11:50] Sculpt steep cliffs above threshold using smoothstep + calculus chain rule
    float thresh = 1.6, width = 1.2, lift = 3.2;
    float s = clamp((height - thresh) / width, 0.0, 1.0);
    float smoothS = s * s * (3.0 - 2.0 * s);
    float dSmoothS = (6.0 * s * (1.0 - s)) / width;

    dh *= (1.0 + lift * dSmoothS);
    height += lift * smoothS;
    return vec3(height, dh);
}

// [18:31 & 21:55] Domain-tiled ellipsoid tree SDF approximation + 3D noise foliage
float sdEllipsoidApprox(vec3 p, vec3 r) {
    float k0 = length(p / r);
    float k1 = length(p / (r * r));
    return k0 * (k0 - 1.0) / max(k1, 1e-4);
}

float mapTrees(vec3 p, float terrH) {
    float cell = 1.35;
    vec2 idx = floor(p.xz / cell);
    vec2 jit = vec2(hash21(idx + 13.7), hash21(idx + 91.3)) - 0.5;
    vec2 centerXZ = (idx + 0.5 + 0.35 * jit) * cell;

    // Band-pass terrain base (low octaves only)
    float baseH = terrainFBM(centerXZ, 4).x;
    float hScale = 0.55 + 0.55 * hash21(idx + 207.1);
    float wScale = 0.42 + 0.22 * hash21(idx + 55.9);

    vec3 localP = p - vec3(centerXZ.x, baseH + 0.55 * hScale, centerXZ.y);
    float d = sdEllipsoidApprox(localP, vec3(wScale, hScale, wScale));

    // [25:09] Distort ellipsoid silhouette with squared 3D noise
    float canopy = noise3(p * 3.8);
    d += 0.16 * canopy * canopy;
    return max(d, -(p.y - terrH + 0.25));
}

// [08:41] Soft penumbra shadows via minimum distance-to-ray ratio R(t) = k * d / t
float softShadow(vec3 ro, vec3 rd) {
    float res = 1.0;
    float t = 0.25;
    for (int i = 0; i < 24; i++) {
        vec3 p = ro + rd * t;
        float h = terrainFBM(p.xz, 5).x;
        float d = p.y - h;
        res = min(res, 6.0 * d / t);
        t += clamp(d, 0.15, 2.5);
        if (res < 0.005 || t > 40.0) break;
    }
    return smoothstep(0.0, 1.0, res);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;

    vec3 ro = vec3(0.0, 4.8, -12.0);
    vec3 ta = vec3(1.2, 2.6, 8.0);
    vec3 ww = normalize(ta - ro);
    vec3 uu = normalize(cross(ww, vec3(0.0, 1.0, 0.0)));
    vec3 vv = cross(uu, ww);
    vec3 rd = normalize(uv.x * uu + uv.y * vv + 1.45 * ww);
    vec3 sun = normalize(vec3(-0.72, 0.36, 0.59));

    // [13:53] Sky gradient & sun glare
    float sunDot = max(dot(rd, sun), 0.0);
    vec3 col = vec3(0.32, 0.56, 0.88) - max(rd.y, 0.0) * vec3(0.18, 0.24, 0.14);
    col = mix(col, vec3(0.75, 0.84, 0.94), exp(-8.0 * max(rd.y, 0.0)));
    col += vec3(1.0, 0.68, 0.35) * pow(sunDot, 12.0) * 0.45;

    // [34:48] Volumetric fractal clouds with low-pass gradient scattering trick
    if (rd.y > 0.02) {
        float t0 = (22.0 - ro.y) / rd.y;
        float t1 = (28.0 - ro.y) / rd.y;
        float dt = (t1 - t0) / 14.0;
        vec4 sum = vec4(0.0);
        for (int i = 0; i < 14; i++) {
            vec3 cp = ro + rd * (t0 + (float(i) + 0.5) * dt);
            float nShape = 0.55 * noise3(cp * 0.06) + 0.28 * noise3(cp * 0.13) + 0.17 * noise3(cp * 0.27);
            float boxFade = 1.0 - abs(cp.y - 25.0) / 3.0;
            float dens = clamp((nShape * boxFade - 0.36) * 2.2, 0.0, 1.0);
            // Low-pass lighting gradient: sample only 1 coarse octave toward the sun!
            float densSun = noise3((cp + sun * 1.4) * 0.06);
            float lit = smoothstep(0.55, 0.25, densSun);
            vec3 cCol = mix(vec3(0.45, 0.55, 0.72), vec3(1.0, 0.96, 0.88), lit);
            float a = dens * 0.38;
            sum.rgb += (1.0 - sum.a) * cCol * a;
            sum.a += (1.0 - sum.a) * a;
        }
        col = col * (1.0 - sum.a) + sum.rgb;
    }

    // Raymarch terrain + trees
    float t = 0.5;
    bool hit = false;
    bool hitTree = false;
    for (int i = 0; i < 84; i++) {
        vec3 p = ro + rd * t;
        float th = terrainFBM(p.xz, 6).x;
        float dTerr = (p.y - th) * 0.55;
        float dTree = mapTrees(p, th) * 0.65;
        float d = min(dTerr, dTree);
        if (d < 0.015 * t) {
            hit = true;
            hitTree = (dTree < dTerr);
            break;
        }
        if (t > 110.0) break;
        t += max(d, 0.06);
    }

    if (hit) {
        vec3 p = ro + rd * t;
        vec3 tInfo = terrainFBM(p.xz, 7);
        vec3 nTerr = normalize(vec3(-tInfo.y, 1.0, -tInfo.z));
        vec3 nor = nTerr;

        // [17:42] Slope-based grass vs rock
        vec3 alb = mix(vec3(0.36, 0.27, 0.21), vec3(0.17, 0.31, 0.11), smoothstep(0.65, 0.88, nTerr.y));
        if (hitTree) {
            vec2 e = vec2(0.04, 0.0);
            vec3 nTree = normalize(vec3(
                mapTrees(p + e.xyy, tInfo.x) - mapTrees(p - e.xyy, tInfo.x),
                mapTrees(p + e.yxy, tInfo.x) - mapTrees(p - e.yxy, tInfo.x),
                mapTrees(p + e.yyx, tInfo.x) - mapTrees(p - e.yyx, tInfo.x)
            ));
            // [26:07] 2:1 normal blend so forest canopy preserves valley macro-shading!
            nor = normalize(mix(nTerr, nTree, 0.66));
            float sp = smoothstep(0.4, 0.7, noise3(p * 0.18));
            alb = mix(vec3(0.11, 0.26, 0.09), vec3(0.34, 0.36, 0.10), sp);
        }

        float sh = softShadow(p + nor * 0.08, sun);
        float diff = max(dot(nor, sun), 0.0);
        float skyFill = 0.5 + 0.5 * nor.y;
        float bounce = max(dot(nor, normalize(vec3(-sun.x, 0.2, -sun.z))), 0.0);

        vec3 halfV = normalize(sun - rd);
        float fres = pow(sqrt(max(1.0 - max(dot(-rd, nor), 0.0), 0.0)), 5.0);
        float spec = pow(max(dot(nor, halfV), 0.0), 9.0) * fres;

        vec3 lit = alb * (
            vec3(1.15, 0.96, 0.76) * diff * sh * 1.45 +
            vec3(0.22, 0.38, 0.62) * skyFill * 0.25 +
            vec3(0.30, 0.22, 0.14) * bounce * 0.18
        ) + vec3(1.0, 0.90, 0.75) * spec * sh * 0.28;

        // [10:35] 3-channel Beer-Lambert atmospheric haze
        vec3 fogTr = exp(-vec3(0.011, 0.014, 0.020) * t);
        vec3 fogCol = mix(vec3(0.55, 0.70, 0.88), vec3(0.75, 0.80, 0.86), 1.0 - exp(-0.015 * t));
        col = mix(fogCol, lit, fogTr);
    }

    // [32:50 & 34:05] Power color grading, sun glare, 20th-root parabolic vignette
    col = clamp(col, 0.0, 1.0);
    col.g = pow(col.g, 0.92);
    col += vec3(1.0, 0.55, 0.22) * pow(sunDot, 4.0) * 0.14;
    vec2 q = fragCoord / iResolution.xy;
    float vig = pow(max(16.0 * q.x * q.y * (1.0 - q.x) * (1.0 - q.y), 0.0), 0.05);
    col *= (0.55 + 0.45 * vig);

    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}

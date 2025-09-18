#pragma once

#include "Core.h"
#include "Geometry.h"
#include "Materials.h"
#include "Sampling.h"

#pragma warning( disable : 4244)

class SceneBounds
{
public:
	Vec3 sceneCentre;
	float sceneRadius;
};

class Light
{
public:
	virtual Vec3 sample(const ShadingData& shadingData, Sampler* sampler, Colour& emittedColour, float& pdf) = 0;
	virtual Colour evaluate(const Vec3& wi) = 0;
	virtual float PDF(const ShadingData& shadingData, const Vec3& wi) = 0;
	virtual bool isArea() = 0;
	virtual Vec3 normal(const ShadingData& shadingData, const Vec3& wi) = 0;
	virtual float totalIntegratedPower() = 0;
	virtual Vec3 samplePositionFromLight(Sampler* sampler, float& pdf) = 0;
	virtual Vec3 sampleDirectionFromLight(Sampler* sampler, float& pdf) = 0;
};

class AreaLight : public Light
{
public:
	Triangle* triangle = NULL;
	Colour emission;
	Vec3 sample(const ShadingData& sd, Sampler* sampler, Colour& Le, float& pdf)
	{
		// 1) sample a point on the emitter (area pdf)
		float pdfA = 0.0f;
		Vec3  xL = triangle->sample(sampler, pdfA);

		// 2) build direction and distance terms
		Vec3  wi = xL - sd.x;
		float dist2 = Dot(wi, wi);
		float dist = sqrtf(std::max(dist2, EPSILON));
		wi =wi/ dist;

		// 3) convert area pdf -> solid-angle pdf
		float cosL = std::max(0.0f, Dot(triangle->gNormal(), -wi));
		if (cosL <= 0.0f || pdfA <= 0.0f) { pdf = 0.0f; Le = Colour(0); return wi; }
		pdf = pdfA * dist2 / cosL; // match your PDF(sd, wi)

		// 4) emitted radiance
		Le = emission;
		return wi; // <-- return a direction, not a position
	}

	Colour evaluate(const Vec3& wi)
	{
		// emits only from the front side: Dot(n, -wi) > 0  <=>  Dot(n, wi) < 0
		return (Dot(wi, triangle->gNormal()) < 0.0f) ? emission : Colour(0);
	}
	float PDF(const ShadingData& sd, const Vec3& wi)
	{
		// need the intersection with the triangle to recover r^2 and cosθ_L
		Ray r(sd.x, wi);
		float t, u, v;
		if (!triangle->rayIntersect(r, t, u, v)) return 0.0f;

		
		Vec3 xL = r.at(t);
		float dist2 = Dot(xL - sd.x, xL - sd.x);
		float cosL = std::max(0.0f, Dot(triangle->gNormal(), -wi));
		if (cosL == 0.0f) return 0.0f;

		float pdfA = 1.0f / triangle->area;
		return pdfA * dist2 / cosL;   // solid-angle pdf

	}
	bool isArea()
	{
		return true;
	}
	Vec3 normal(const ShadingData& shadingData, const Vec3& wi)
	{
		return triangle->gNormal();
	}
	float totalIntegratedPower()
	{
		return (triangle->area * emission.Lum());
	}
	Vec3 samplePositionFromLight(Sampler* sampler, float& pdf)
	{
		return triangle->sample(sampler, pdf);
	}
	Vec3 sampleDirectionFromLight(Sampler* sampler, float& pdf)
	{
		// Sample a direction in the hemisphere oriented along the normal using cosine sampling
		float r1 = sampler->next();
		float r2 = sampler->next();
		
		// Cosine weighted hemisphere sampling
		float phi = 2.0f * M_PI * r1;
		float cosTheta = sqrtf(r2);  // Cosine weighted
		float sinTheta = sqrtf(1.0f - r2);
		
		Vec3 wi = Vec3(cosf(phi) * sinTheta, 
		              sinf(phi) * sinTheta,
		              cosTheta);

		Vec3 normal = triangle->gNormal();
		Frame frame;
		frame.fromVector(normal);

		Vec3 worldWi = frame.toWorld(wi);
		
		// PDF for cosine sampling is cos(theta)/pi
		pdf = cosTheta / M_PI;

		return worldWi;
	}
};

class BackgroundColour : public Light
{
public:
	Colour emission;
	BackgroundColour(Colour _emission)
	{
		emission = _emission;
	}
	Vec3 sample(const ShadingData& shadingData, Sampler* sampler, Colour& reflectedColour, float& pdf)
	{
		Vec3 wi = SamplingDistributions::uniformSampleSphere(sampler->next(), sampler->next());
		pdf = SamplingDistributions::uniformSpherePDF(wi);
		reflectedColour = emission;
		return wi;
	}
	Colour evaluate(const Vec3& wi)
	{
		return emission;
	}
	float PDF(const ShadingData& shadingData, const Vec3& wi)
	{
		return SamplingDistributions::uniformSpherePDF(wi);
	}
	bool isArea()
	{
		return false;
	}
	Vec3 normal(const ShadingData& shadingData, const Vec3& wi)
	{
		return -wi;
	}
	float totalIntegratedPower()
	{
		return emission.Lum() * 4.0f * M_PI;
	}
	Vec3 samplePositionFromLight(Sampler* sampler, float& pdf)
	{
		Vec3 p = SamplingDistributions::uniformSampleSphere(sampler->next(), sampler->next());
		p = p * use<SceneBounds>().sceneRadius;
		p = p + use<SceneBounds>().sceneCentre;
		pdf = 1.0f / (4.0f * M_PI * use<SceneBounds>().sceneRadius * use<SceneBounds>().sceneRadius);
		
		return p;
	}
	Vec3 sampleDirectionFromLight(Sampler* sampler, float& pdf)
	{
		Vec3 wi = SamplingDistributions::uniformSampleSphere(sampler->next(), sampler->next());
		pdf = SamplingDistributions::uniformSpherePDF(wi);
		return wi;
	}
};

inline float balanceHeuristic(float pdfA, float pdfB)
{
	return pdfA / (pdfA + pdfB);
}

inline int clamp(int value, int min, int max) {
    if (value < min) return min;
    if (value > max) return max;
    return value;
}

class EnvironmentMap : public Light {
public:
	Texture* env;
	std::vector<float> luminanceTable, marginalCDF;
	std::vector<std::vector<float>> conditionalCDF;
	float sumW = 0.0f;  // <— add this

	EnvironmentMap(Texture* _env) : env(_env) {
		buildImportanceTables();
	}

	void buildImportanceTables() {
		int W = env->width, H = env->height;
		luminanceTable.resize(W * H);
		marginalCDF.assign(H + 1, 0.0f);
		conditionalCDF.assign(H, std::vector<float>(W + 1, 0.0f));

		for (int i = 0; i < H; ++i) {
			float sinTheta = sinf(M_PI * (i + 0.5f) / H);
			for (int j = 0; j < W; ++j) {
				float w = env->texels[i * W + j].Lum() * sinTheta;
				luminanceTable[i * W + j] = w;
				conditionalCDF[i][j + 1] = conditionalCDF[i][j] + w;
			}
			float rowSum = conditionalCDF[i][W];
			if (rowSum > 0) {
				for (int j = 1; j <= W; ++j) conditionalCDF[i][j] /= rowSum;
			}
			marginalCDF[i + 1] = marginalCDF[i] + rowSum;
		}
		sumW = marginalCDF[H];     // total luminance * sinθ
		if (sumW > 0) {
			for (int i = 1; i <= H; ++i)
				marginalCDF[i] /= sumW;
		}
	}

	/*Vec3 sample(const ShadingData&, Sampler* s, Colour& Le, float& pdf) {
		int W = env->width, H = env->height;
		float u1 = s->next(), u2 = s->next();

		int ti = findInterval(u1, marginalCDF);
		int pj = findInterval(u2, conditionalCDF[ti]);

		float theta = M_PI * (ti + 0.5f) / H;
		float phi = 2.0f * M_PI * (pj + 0.5f) / W;
		float sinT = sinf(theta);

		Vec3 wi(sinT * cosf(phi), cosf(theta), sinT * sinf(phi));

		float w = luminanceTable[ti * W + pj];
		if (w > 0 && sinT > 0 && sumW > 0) {
			pdf = (w / sumW) * (W * H) / (2.0f * M_PI * M_PI * sinT);
		}
		else {
			pdf = 0.0f;
		}

		Le = evaluate(wi);
		return wi;
	}*/
	Vec3 sample(const ShadingData&, Sampler* s, Colour& Le, float& pdf)
	{
		const int W = env->width, H = env->height;
		const float u1 = s->next(), u2 = s->next();

		// pick row (theta) by marginal CDF, then column (phi) by conditional CDF
		auto findInterval = [&](float u, const std::vector<float>& cdf) {
			int first = 0, len = (int)cdf.size();
			while (len > 0) {
				int half = len >> 1, mid = first + half;
				if (cdf[mid] <= u) { first = mid + 1; len -= half + 1; }
				else len = half;
			}
			return clamp(first - 1, 0, (int)cdf.size() - 2);
			};

		int ti = findInterval(u1, marginalCDF);
		int pj = findInterval(u2, conditionalCDF[ti]);

		float theta = M_PI * (ti + 0.5f) / H;
		float phi = 2.0f * M_PI * (pj + 0.5f) / W;
		float sinT = sinf(theta);

		Vec3 wi(sinT * cosf(phi), cosf(theta), sinT * sinf(phi));

		// pdf over solid angle: (discrete luminance weight) -> continuous Ω pdf
		float w = luminanceTable[ti * W + pj];
		if (w > 0 && sinT > 0 && sumW > 0)
			pdf = (w / sumW) * (W * H) / (2.0f * M_PI * M_PI * sinT);
		else
			pdf = 0.0f;

		Le = evaluate(wi);
		return wi;
	}

	/*float PDF(const ShadingData&, const Vec3& wi) {
		int W = env->width, H = env->height;
		float u = atan2f(wi.z, wi.x); if (u < 0) u += 2.0f * M_PI;
		float v = acosf(wi.y);

		int pj = clamp(int((u / (2.0f * M_PI)) * W), 0, W - 1);
		int ti = clamp(int((v / M_PI) * H), 0, H - 1);

		float theta = M_PI * (ti + 0.5f) / H;
		float sinT = sinf(theta);
		float w = luminanceTable[ti * W + pj];

		if (w > 0 && sinT > 0 && sumW > 0)
			return (w / sumW) * (W * H) / (2.0f * M_PI * M_PI * sinT);
		return 0.0f;
	}*/
	float PDF(const ShadingData&, const Vec3& wi)
	{
		const int W = env->width, H = env->height;
		float u = atan2f(wi.z, wi.x); if (u < 0) u += 2.0f * M_PI;
		float v = acosf(wi.y);

		int pj = clamp(int((u / (2.0f * M_PI)) * W), 0, W - 1);
		int ti = clamp(int((v / M_PI) * H), 0, H - 1);

		float theta = M_PI * (ti + 0.5f) / H;
		float sinT = sinf(theta);
		float w = luminanceTable[ti * W + pj];

		if (w > 0 && sinT > 0 && sumW > 0)
			return (w / sumW) * (W * H) / (2.0f * M_PI * M_PI * sinT);
		return 0.0f;
	}

	Colour evaluate(const Vec3& wi) override
	{
		float u = atan2f(wi.z, wi.x);
		if (u < 0.0f) u += 2.0f * M_PI;
		u = u / (2.0f * M_PI);
		float v = acosf(wi.y) / M_PI;
		return env->sample(u, v);
	}

	static int findInterval(float u, const std::vector<float>& cdf) {
		int first = 0;
		int len = (int)cdf.size();
		while (len > 0) {
			int half = len >> 1;
			int middle = first + half;
			if (cdf[middle] <= u) { first = middle + 1; len -= half + 1; }
			else { len = half; }
		}
		return clamp(first - 1, 0, (int)cdf.size() - 2);
	}
	bool isArea() override { return false; }

	Vec3 normal(const ShadingData&, const Vec3& wi) override { return -wi; }

	float totalIntegratedPower() override {
		float total = 0;
		for (int i = 0; i < env->height; ++i) {
			float sinTheta = sinf((float(i) / (float)env->height) * M_PI);
			for (int n = 0; n < env->width; ++n)
				total += env->texels[i * env->width + n].Lum() * sinTheta;
		}
		total /= float(env->width * env->height);
		return total * 4.0f * M_PI;
	}

	Vec3 samplePositionFromLight(Sampler* s, float& pdf) override {
		Vec3 p = SamplingDistributions::uniformSampleSphere(s->next(), s->next());
		p = p * use<SceneBounds>().sceneRadius + use<SceneBounds>().sceneCentre;
		pdf = 1.0f / (4.0f * M_PI * SQ(use<SceneBounds>().sceneRadius));
		return p;
	}

	Vec3 sampleDirectionFromLight(Sampler* s, float& pdf) override {
		int W = env->width, H = env->height;
		float u1 = s->next(), u2 = s->next();
		int ti = findInterval(u1, marginalCDF);
		int pj = findInterval(u2, conditionalCDF[ti]);
		float theta = M_PI * (ti + 0.5f) / H;
		float phi = 2.0f * M_PI * (pj + 0.5f) / W;
		float sinT = sinf(theta);
		Vec3 wi(sinT * cosf(phi), cosf(theta), sinT * sinf(phi));
		float w = luminanceTable[ti * W + pj];
		if (w > 0 && sinT > 0 && sumW > 0)
			pdf = (w / sumW) * (W * H) / (2.0f * M_PI * M_PI * sinT);
		else
			pdf = 0.0f;
		return wi;
	}
	// ---- end added overrides ----
};


class VPL {
public:
	ShadingData shadingData;
	Colour Le;  // Emitted radiance

	void init(const ShadingData& _shadingData, const Colour& _Le) {
		shadingData = _shadingData;
		Le = _Le;
	}
};
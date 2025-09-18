#pragma once

#include "Core.h"
#include "Imaging.h"
#include "Sampling.h"

#pragma warning( disable : 4244)
#pragma warning( disable : 4305) // Double to float

class BSDF;

class ShadingData
{
public:
	Vec3 x;
	Vec3 wo;
	Vec3 sNormal;
	Vec3 gNormal;
	float tu;
	float tv;
	Frame frame;
	BSDF* bsdf;
	float t;
	ShadingData() {}
	ShadingData(Vec3 _x, Vec3 n)
	{
		x = _x;
		gNormal = n;
		sNormal = n;
		bsdf = NULL;
	}
};

// === GGX half-vector sampling proportional to NDF (local space) ===

// Sample m ~ D(m) * cos(theta_m)


class ShadingHelper
{
public:
	static float fresnelDielectric(float cosTheta, float iorInt, float iorExt)
	{
		// Add code here
		float etaI = iorInt;
		float etaT = iorExt;

		if (cosTheta < 0.0f) {
			std::swap(etaI, etaT);
			cosTheta = fabsf(cosTheta);
		}

		float sinThetaI = sqrtf(std::max(0.0f, 1.0f - cosTheta * cosTheta));
		float sinThetaT = etaI / etaT * sinThetaI;

		if (sinThetaT >= 1.0f) return 1.0f;  // Total internal reflection

		float cosThetaT = sqrtf(std::max(0.0f, 1.0f - sinThetaT * sinThetaT));
		float Rs = ((etaT * cosTheta) - (etaI * cosThetaT)) / ((etaT * cosTheta) + (etaI * cosThetaT));
		float Rp = ((etaI * cosTheta) - (etaT * cosThetaT)) / ((etaI * cosTheta) + (etaT * cosThetaT));
		return (Rs * Rs + Rp * Rp) * 0.5f;
	}
	static Colour fresnelConductor(float cosTheta, Colour ior, Colour k)
	{
		// Add code here
		float cosTheta2 = cosTheta * cosTheta;
		float sinTheta2 = 1.0f - cosTheta2;
		Colour ior2 = ior * ior;
		Colour k2 = k * k;

		// Calculate common terms
		Colour t0 = ior2 - k2 - Colour(sinTheta2, sinTheta2, sinTheta2);
		Colour a2b2 = Colour(
			std::sqrt((t0.r * t0.r) + 4.0f * ior2.r * k2.r),
			std::sqrt((t0.g * t0.g) + 4.0f * ior2.g * k2.g),
			std::sqrt((t0.b * t0.b) + 4.0f * ior2.b * k2.b)
		);

		Colour t1 = a2b2 + Colour(cosTheta2, cosTheta2, cosTheta2);
		Colour t2 = a2b2 * 2.0f * cosTheta;
		Colour Rs = (t1 - t2) / (t1 + t2);

		Colour t3 = a2b2 * cosTheta2 + Colour(sinTheta2 * sinTheta2, sinTheta2 * sinTheta2, sinTheta2 * sinTheta2);
		Colour t4 = t2 * sinTheta2;
		Colour Rp = (Rs * (t3 - t4)) / (t3 + t4);

		// Average the parallel and perpendicular reflectances
		return (Rs + Rp) * 0.5f;
	}
	static float lambdaGGX(Vec3 w, float alpha) {
		float cosTheta = fmaxf(0.0f, w.z);
		float sinTheta = sqrtf(fmaxf(0.0f, 1.0f - cosTheta * cosTheta));
		float tanTheta = (cosTheta > 0.0f) ? (sinTheta / cosTheta) : 0.0f;
		float a = alpha * tanTheta;                   // note: alpha * tanθ (not 1/(alpha*tanθ))
		return 0.5f * (-1.0f + sqrtf(1.0f + a * a * 4.0f));
	}
	static float Gggx(Vec3 wi, Vec3 wo, float alpha)
	{
		// Add code here
		float G1_wi = 1.0f / (1.0f + lambdaGGX(wi, alpha));
		float G1_wo = 1.0f / (1.0f + lambdaGGX(wo, alpha));
		return G1_wi * G1_wo;
	}
	static float Dggx(Vec3 h, float alpha)
	{
		// Add code here
		float cosTheta = std::max(0.0f, h.z);
		float cosTheta2 = cosTheta * cosTheta;
		float alpha2 = alpha * alpha;

		float denom = (cosTheta2 * (alpha2 - 1.0f) + 1.0f);
		denom = M_PI * denom * denom;

		return alpha2 / denom;
	}
};

inline Vec3 sampleGGX_Half_NDF(float u1, float u2, float alpha)
{
	// GGX NDF sampling (Walter 2007): tan^2(theta) = a^2 * u / (1-u)
	float phi = 2.0f * M_PI * u1;
	float t2 = (u2 <= 0.999999f) ? (alpha * alpha * (u2 / (1.0f - u2))) : 1e16f;
	float cosT = 1.0f / sqrtf(1.0f + t2);
	float sinT = sqrtf(fmaxf(0.0f, 1.0f - cosT * cosT));
	return Vec3(sinT * cosf(phi), sinT * sinf(phi), cosT); // LOCAL
}

// pdf over the half-vector in local space (NDF * cos)
inline float pdfGGX_Half_NDF(const Vec3& mL, float alpha)
{
	float c = fmaxf(0.0f, mL.z);
	return ShadingHelper::Dggx(mL, alpha) * c;
}

// pdf over directions for reflection
inline float pdfGGX_Reflect(const Vec3& woL, const Vec3& wiL, const Vec3& mL, float alpha)
{
	float denom = 4.0f * fmaxf(EPSILON, fabsf(Dot(woL, mL)));
	return pdfGGX_Half_NDF(mL, alpha) / denom;
}
class BSDF
{
public:
	Colour emission;
	virtual Vec3 sample(const ShadingData& shadingData, Sampler* sampler, Colour& reflectedColour, float& pdf) = 0;
	virtual Colour evaluate(const ShadingData& shadingData, const Vec3& wi) = 0;
	virtual float PDF(const ShadingData& shadingData, const Vec3& wi) = 0;
	virtual bool isPureSpecular() = 0;
	virtual bool isTwoSided() = 0;
	// in class BSDF (public:)
	virtual bool firstHitAlbedo(const ShadingData& sd, Colour& out) const { return false; }

	bool isLight()
	{
		return emission.Lum() > 0 ? true : false;
	}
	void addLight(Colour _emission)
	{
		emission = _emission;
	}
	Colour emit(const ShadingData& shadingData, const Vec3& wi)
	{
		return emission;
	}
	virtual float mask(const ShadingData& shadingData) = 0;
};


class DiffuseBSDF : public BSDF
{
public:
	Texture* albedo;
	DiffuseBSDF() = default;
	DiffuseBSDF(Texture* _albedo)
	{
		albedo = _albedo;
	}
	Vec3 sample(const ShadingData& sd, Sampler* s, Colour& f, float& pdf)
	{
		// sample in local, then to world
		Vec3 wiL = SamplingDistributions::cosineSampleHemisphere(s->next(), s->next());
		Vec3 wi = sd.frame.toWorld(wiL);

		// BRDF value (no cosine here)
		f = albedo->sample(sd.tu, sd.tv) / M_PI;

		// pdf for cosine sampling
		pdf = std::max(0.0f, wiL.z) / M_PI;
		return wi;
	}

	Colour evaluate(const ShadingData& sd, const Vec3& wi)
	{
		// BRDF only, no cosine
		return albedo->sample(sd.tu, sd.tv) / M_PI;
	}

	float PDF(const ShadingData& sd, const Vec3& wi)
	{
		Vec3 wiL = sd.frame.toLocal(wi);
		if (wiL.z <= 0.0f) return 0.0f;
		return wiL.z / M_PI;
	}

	bool isPureSpecular()
	{
		return false;
	}
	bool isTwoSided()
	{
		return true;
	}
	float mask(const ShadingData& shadingData)
	{
		return albedo->sampleAlpha(shadingData.tu, shadingData.tv);
	}
	bool firstHitAlbedo(const ShadingData& sd, Colour& out) const override {
		out = albedo ? albedo->sample(sd.tu, sd.tv) : Colour(1.0f);
		return true;
	}
};

class MirrorBSDF : public BSDF
{
public:
	Texture* albedo;

	MirrorBSDF() = default;
	MirrorBSDF(Texture* _albedo)
	{
		albedo = _albedo;
	}

	Vec3 sample(const ShadingData& shadingData, Sampler* /*sampler*/,
		Colour& reflectedColour, float& pdf)
	{
		Vec3 wo = shadingData.wo;
		Vec3 n = shadingData.sNormal;

		// Perfect reflection
		Vec3 wi = wo - n * 2.0f * Dot(wo, n);

		reflectedColour = Colour(1.0f);
		pdf = 1.0f;   // deterministic
		return wi.normalize();
	}

	Colour evaluate(const ShadingData&, const Vec3&)
	{
		// Delta distribution -> return black
		return Colour(0.0f);
	}

	float PDF(const ShadingData& shadingData, const Vec3& wi)
	{
		Vec3 wo = shadingData.wo;
		Vec3 n = shadingData.sNormal;
		Vec3 refl = wo - n * 2.0f * Dot(wo, n);

		return ((wi - refl).lengthSq() < EPSILON) ? 1.0f : 0.0f;
	}

	bool isPureSpecular() { return true; }
	bool isTwoSided() { return true; }

	float mask(const ShadingData& shadingData)
	{
		return albedo->sampleAlpha(shadingData.tu, shadingData.tv);
	}
	bool firstHitAlbedo(const ShadingData&, Colour& out) const override {
		out = Colour(0.0f);   // no diffuse albedo guide
		return false;
	}

};


class ConductorBSDF : public BSDF
{
public:
	Texture* albedo = nullptr;
	Colour   eta, k;
	float    alpha = 0.2f;

	ConductorBSDF() = default;
	ConductorBSDF(Texture* _albedo, Colour _eta, Colour _k, float roughness)
	{
		albedo = _albedo; eta = _eta; k = _k;
		alpha = 1.62142f * sqrtf(roughness); // your mapping
	}

	Vec3 sample(const ShadingData& sd, Sampler* s, Colour& f, float& pdf)
	{
		// work in LOCAL frame (z = normal)
		Vec3 woL = sd.frame.toLocal(sd.wo);
		if (woL.z <= 0.0f) { pdf = 0.0f; f = Colour(0); return sd.wo; }

		// 1) sample half-vector m ~ D * cos
		Vec3 mL = sampleGGX_Half_NDF(s->next(), s->next(), alpha);

		// 2) reflect
		Vec3 wiL = woL - mL * (2.0f * Dot(woL, mL));
		if (wiL.z <= 0.0f) { pdf = 0.0f; f = Colour(0); return sd.frame.toWorld(wiL); }

		// 3) BRDF terms in local space
		float  cosHM = fmaxf(0.0f, Dot(wiL, mL));
		Colour F = ShadingHelper::fresnelConductor(cosHM, eta, k);
		float  D = ShadingHelper::Dggx(mL, alpha);
		float  G = ShadingHelper::Gggx(woL, wiL, alpha);

		// f = D G F / (4 |n·wo||n·wi|)
		f = albedo->sample(sd.tu, sd.tv) * F * (G * D) /
			(4.0f * fmaxf(EPSILON, fabsf(woL.z)) * fmaxf(EPSILON, fabsf(wiL.z)));


		// 4) pdf over directions
		pdf = pdfGGX_Reflect(woL, wiL, mL, alpha);

		return sd.frame.toWorld(wiL);
	}

	Colour evaluate(const ShadingData& sd, const Vec3& wi)
	{
		Vec3 woL = sd.frame.toLocal(sd.wo);
		Vec3 wiL = sd.frame.toLocal(wi);
		if (woL.z <= 0.0f || wiL.z <= 0.0f) return Colour(0);

		Vec3 hL = (wiL + woL).normalize();

		Colour F = ShadingHelper::fresnelConductor(fmaxf(0.0f, Dot(wiL, hL)), eta, k);
		float  D = ShadingHelper::Dggx(hL, alpha);
		float  G = ShadingHelper::Gggx(woL, wiL, alpha);

		return albedo->sample(sd.tu, sd.tv) * F * (G * D) /
			(4.0f * fmaxf(EPSILON, fabsf(woL.z)) * fmaxf(EPSILON, fabsf(wiL.z)));
	}

	float PDF(const ShadingData& sd, const Vec3& wi)
	{
		Vec3 woL = sd.frame.toLocal(sd.wo);
		Vec3 wiL = sd.frame.toLocal(wi);
		if (woL.z <= 0.0f || wiL.z <= 0.0f) return 0.0f;

		Vec3 hL = (wiL + woL).normalize();
		return pdfGGX_Reflect(woL, wiL, hL, alpha);
	}

	bool  isPureSpecular() { return false; }
	bool  isTwoSided() { return true; }
	float mask(const ShadingData& sd) { return albedo->sampleAlpha(sd.tu, sd.tv); }
	bool firstHitAlbedo(const ShadingData&, Colour& out) const override {
		out = Colour(0.0f);   // no diffuse albedo guide
		return false;
	}

};





class GlassBSDF : public BSDF
{
public:
	Texture* albedo;
	float intIOR;
	float extIOR;
	GlassBSDF() = default;
	GlassBSDF(Texture* _albedo, float _intIOR, float _extIOR)
	{
		albedo = _albedo;
		intIOR = _intIOR;
		extIOR = _extIOR;
	}
	Vec3 sample(const ShadingData& shadingData, Sampler* sampler,
		Colour& reflectedColour, float& pdf)
	{
		Vec3 wo = shadingData.wo;
		Vec3 normal = shadingData.sNormal;
		float etaI = extIOR;
		float etaT = intIOR;

		if (Dot(wo, normal) < 0.0f) {
			std::swap(etaI, etaT);
			normal = -normal;
		}

		float cosThetaI = std::max(-1.0f, std::min(1.0f, Dot(wo, normal)));
		float eta = etaI / etaT;
		float sinThetaI2 = 1.0f - cosThetaI * cosThetaI;
		float sinThetaT2 = eta * eta * sinThetaI2;
		float fresnel = ShadingHelper::fresnelDielectric(cosThetaI, etaI, etaT);

		Colour baseColor = albedo->sample(shadingData.tu, shadingData.tv);

		if (sampler->next() < fresnel || sinThetaT2 >= 1.0f) {
			// Reflection
			Vec3 wi = wo - normal * 2.0f * Dot(wo, normal);
			reflectedColour = Colour(1.0f);      // delta reflection
			pdf = fresnel;                       // branch probability
			return wi.normalize();
		}
		else {
			// Refraction
			float cosThetaT = sqrtf(1.0f - sinThetaT2);
			Vec3 wi = -wo * eta + normal * (eta * cosThetaI - cosThetaT);

			// --- key fix: scale transmission ---
			// Use eta^2 so that (bsdf/pdf) carries the correct energy when you skip the cosine.
			reflectedColour = Colour(eta * eta);

			pdf = 1.0f - fresnel;                // branch probability
			return wi.normalize();
		}
	}

	
	Colour evaluate(const ShadingData&, const Vec3&)
	{
		return Colour(0.0f);
	}


	float PDF(const ShadingData& shadingData, const Vec3& wi)
	{
		Vec3 wo = shadingData.wo;
		Vec3 normal = shadingData.sNormal;
		float etaI = extIOR;
		float etaT = intIOR;
		
		if (Dot(wo, normal) < 0.0f) {
			std::swap(etaI, etaT);
			normal = -normal;
		}
		
		float cosThetaI = std::max(-1.0f, std::min(1.0f, Dot(wo, normal)));
		float fresnel = ShadingHelper::fresnelDielectric(cosThetaI, etaI, etaT);
		
		// Check reflection
		Vec3 reflectedDir = wo - normal * 2.0f * Dot(wo, normal);
		if ((wi - reflectedDir).lengthSq() < EPSILON) {
			return fresnel;
		}
		
		// Check refraction
		float sinThetaI2 = 1.0f - cosThetaI * cosThetaI;
		float eta = etaI / etaT;
		float sinThetaT2 = eta * eta * sinThetaI2;
		
		if (sinThetaT2 < 1.0f) {
			float cosThetaT = sqrtf(1.0f - sinThetaT2);
			Vec3 refractedDir = -wo * eta + normal * (eta * cosThetaI - cosThetaT);
			if ((wi - refractedDir).lengthSq() < EPSILON) {
				return 1.0f - fresnel;
			}
		}
		
		return 0.0f;
	}

	bool isPureSpecular()
	{
		return true;
	}

	bool isTwoSided()
	{
		return true;
	}

	float mask(const ShadingData& shadingData)
	{
		return albedo->sampleAlpha(shadingData.tu, shadingData.tv);
	}
	bool firstHitAlbedo(const ShadingData&, Colour& out) const override {
		out = Colour(0.0f);   // no diffuse albedo guide
		return false;
	}

};

class DielectricBSDF : public BSDF
{
public:
	Texture* albedo;
	float intIOR;
	float extIOR;
	float alpha;
	DielectricBSDF() = default;
	DielectricBSDF(Texture* _albedo, float _intIOR, float _extIOR, float roughness)
	{
		albedo = _albedo;
		intIOR = _intIOR;
		extIOR = _extIOR;
		alpha = 1.62142f * sqrtf(roughness);
	}

	Vec3 sample(const ShadingData& shadingData, Sampler* sampler, Colour& reflectedColour, float& pdf)
	{
		Vec3 wo = shadingData.wo;
		Vec3 normal = shadingData.sNormal;
		float cosThetaO = Dot(wo, normal);

		// Handle ray entering/exiting the medium
		float etaI = extIOR;
		float etaT = intIOR;
		if (cosThetaO < 0.0f) {
			std::swap(etaI, etaT);
			normal = -normal;
			cosThetaO = -cosThetaO;
		}

		// Compute Fresnel term for the outgoing direction
		float F = ShadingHelper::fresnelDielectric(cosThetaO, etaI, etaT);

		// Choose between specular and diffuse based on Fresnel
		if (sampler->next() < F) {
			// Sample microfacet normal using GGX distribution
			float r1 = sampler->next();
			float r2 = sampler->next();
			
			float phi = 2.0f * M_PI * r1;
			float theta = atanf(alpha * sqrtf(r2 / (1.0f - r2)));
			
			// Compute half vector in local space
			float cosTheta = cosf(theta);
			float sinTheta = sinf(theta);
			Vec3 m = Vec3(
				sinTheta * cosf(phi),
				sinTheta * sinf(phi),
				cosTheta
			);
			
			// Transform to world space
			m = shadingData.frame.toWorld(m);
			
			// Compute reflected direction
			Vec3 wi = wo - m * 2.0f * Dot(wo, m);
			
			// Compute BRDF terms
			float G = ShadingHelper::Gggx(wo, wi, alpha);
			float D = ShadingHelper::Dggx(m, alpha);
			
			// Get base color and compute specular color
			Colour baseColor = albedo->sample(shadingData.tu, shadingData.tv);
			Colour specColor = Colour(0.04f, 0.04f, 0.04f) + baseColor * 0.1f;
			
			reflectedColour = specColor * F * G * D / 
				(4.0f * std::max(EPSILON, cosThetaO));
			
			pdf = F * (D * std::max(0.0f, Dot(m, normal))) /
				(4.0f * std::max(EPSILON, Dot(wo, m)));
			
			return wi.normalize();
		} else {
			// Sample diffuse component using cosine-weighted sampling
			Vec3 wi = SamplingDistributions::cosineSampleHemisphere(sampler->next(), sampler->next());
			wi = shadingData.frame.toWorld(wi);
			
			float cosThetaI = std::max(0.0f, Dot(wi, normal));
			
			// Compute diffuse color with Fresnel attenuation
			Colour baseColor = albedo->sample(shadingData.tu, shadingData.tv);
			reflectedColour = baseColor * (1.0f - F) * cosThetaI / M_PI;
			
			pdf = (1.0f - F) * cosThetaI / M_PI;
			
			return wi;
		}
	}

	Colour evaluate(const ShadingData& shadingData, const Vec3& wi)
	{
		Vec3 wo = shadingData.wo;
		Vec3 normal = shadingData.sNormal;
		float cosThetaO = Dot(wo, normal);
		float cosThetaI = Dot(wi, normal);

		// Handle ray entering/exiting the medium
		float etaI = extIOR;
		float etaT = intIOR;
		if (cosThetaO < 0.0f) {
			std::swap(etaI, etaT);
			normal = -normal;
			cosThetaO = -cosThetaO;
			cosThetaI = -cosThetaI;
		}

		if (cosThetaI <= 0.0f || cosThetaO <= 0.0f) {
			return Colour(0.0f, 0.0f, 0.0f);
		}

		// Compute half vector and Fresnel term
		Vec3 h = (wi + wo).normalize();
		float F = ShadingHelper::fresnelDielectric(cosThetaO, etaI, etaT);

		// Compute BRDF terms
		float G = ShadingHelper::Gggx(wo, wi, alpha);
		float D = ShadingHelper::Dggx(h, alpha);

		// Get base color
		Colour baseColor = albedo->sample(shadingData.tu, shadingData.tv);
		
		// Compute specular component
		Colour specColor = Colour(0.04f, 0.04f, 0.04f) + baseColor * 0.1f;
		Colour specular = specColor * F * G * D / (4.0f * cosThetaO * cosThetaI);

		// Compute diffuse component with Fresnel attenuation
		Colour diffuse = baseColor * (1.0f - F) * cosThetaI / M_PI;

		return specular + diffuse;
	}

	float PDF(const ShadingData& shadingData, const Vec3& wi)
	{
		Vec3 wo = shadingData.wo;
		Vec3 normal = shadingData.sNormal;
		float cosThetaO = Dot(wo, normal);

		// Handle ray entering/exiting the medium
		if (cosThetaO < 0.0f) {
			normal = -normal;
			cosThetaO = -cosThetaO;
		}

		float cosThetaI = std::max(0.0f, Dot(wi, normal));
		if (cosThetaI <= 0.0f) return 0.0f;

		// Compute Fresnel term
		float F = ShadingHelper::fresnelDielectric(cosThetaO, extIOR, intIOR);

		// Compute half vector
		Vec3 h = (wi + wo).normalize();

		// Compute specular PDF
		float specularPdf = F * (ShadingHelper::Dggx(h, alpha) * std::max(0.0f, Dot(h, normal))) /
			(4.0f * std::max(EPSILON, Dot(wo, h)));

		// Compute diffuse PDF
		float diffusePdf = (1.0f - F) * cosThetaI / M_PI;

		return specularPdf + diffusePdf;
	}

	bool isPureSpecular()
	{
		return false;
	}

	bool isTwoSided()
	{
		return true;
	}

	float mask(const ShadingData& shadingData)
	{
		return albedo->sampleAlpha(shadingData.tu, shadingData.tv);
	}
	bool firstHitAlbedo(const ShadingData& sd, Colour& out) const override
	{
		out = albedo ? albedo->sample(sd.tu, sd.tv) : Colour(0.f);
		return true;
	}
};

class OrenNayarBSDF : public BSDF
{
public:
	Texture* albedo;
	float A, B;  // Precomputed coefficients
	OrenNayarBSDF() = default;
	OrenNayarBSDF(Texture* _albedo, float _sigma)
	{
		albedo = _albedo;
		// Precompute A and B coefficients for better numerical stability
		float sigma2 = _sigma * _sigma;
		A = 1.0f;
		B = sigma2 / (sigma2 + 0.5f);  // Modified coefficient calculation
	}

	Vec3 sample(const ShadingData& shadingData, Sampler* sampler, Colour& reflectedColour, float& pdf)
	{
		// Use cosine-weighted hemisphere sampling for better convergence
		float r1 = sampler->next();
		float r2 = sampler->next();
		Vec3 wi = SamplingDistributions::cosineSampleHemisphere(r1, r2);
		wi = shadingData.frame.toWorld(wi);

		// Compute PDF and BRDF value
		pdf = std::max(0.0f, Dot(wi, shadingData.sNormal)) / M_PI;
		reflectedColour = evaluate(shadingData, wi);

		return wi;
	}

	Colour evaluate(const ShadingData& shadingData, const Vec3& wi)
	{
		Vec3 wo = shadingData.wo;
		float cosThetaI = std::max(0.0f, Dot(wi, shadingData.sNormal));
		float cosThetaO = std::max(0.0f, Dot(wo, shadingData.sNormal));

		if (cosThetaI <= 0.0f || cosThetaO <= 0.0f) {
			return Colour(0.0f, 0.0f, 0.0f);
		}

		// Compute view-dependent terms
		float thetaI = acosf(cosThetaI);
		float thetaO = acosf(cosThetaO);
		
		// Compute azimuth difference
		Vec3 wiProj = (wi - shadingData.sNormal * cosThetaI).normalize();
		Vec3 woProj = (wo - shadingData.sNormal * cosThetaO).normalize();
		float cosPhi = std::max(-1.0f, std::min(1.0f, Dot(wiProj, woProj)));
		
		// Compute alpha and beta terms
		float alpha = std::max(thetaI, thetaO);
		float beta = std::min(thetaI, thetaO);

		// Compute Oren-Nayar model
		float C1 = 1.0f - 0.5f * B / (B + 0.33f);
		float C2 = 0.45f * B / (B + 0.09f);
		
		float C3 = sin(alpha) * tan(beta);
		
		// Compute geometric factor
		float G = std::max(0.0f, cosPhi) * C3;
		
		// Combine terms for final result
		float L = C1 + C2 * G;
		
		// Get base color and apply Oren-Nayar factor
		Colour baseColor = albedo->sample(shadingData.tu, shadingData.tv);
		return baseColor * L / M_PI;
	}

	float PDF(const ShadingData& shadingData, const Vec3& wi)
	{
		// Use cosine-weighted PDF for better importance sampling
		float cosTheta = std::max(0.0f, Dot(wi, shadingData.sNormal));
		return cosTheta / M_PI;
	}

	bool isPureSpecular()
	{
		return false;
	}

	bool isTwoSided()
	{
		return true;
	}

	float mask(const ShadingData& shadingData)
	{
		return albedo->sampleAlpha(shadingData.tu, shadingData.tv);
	}
	bool firstHitAlbedo(const ShadingData& sd, Colour& out) const override
	{
		out = albedo ? albedo->sample(sd.tu, sd.tv) : Colour(0.f);
		return true;
	}
};

class PlasticBSDF : public BSDF
{
public:
	Texture* albedo;
	float intIOR;
	float extIOR;
	float alpha;
	PlasticBSDF() = default;
	PlasticBSDF(Texture* _albedo, float _intIOR, float _extIOR, float roughness)
	{
		albedo = _albedo;
		intIOR = _intIOR;
		extIOR = _extIOR;
		// Reduce the added roughness to keep more specular definition
		alpha = 1.62142f * sqrtf(roughness + 0.05f);
	}
	Vec3 sample(const ShadingData& sd, Sampler* s, Colour& f, float& pdf)
	{
		Vec3 woL = sd.frame.toLocal(sd.wo);
		float Fwo = ShadingHelper::fresnelDielectric(std::max(0.0f, woL.z), intIOR, extIOR);

		// weight for choosing specular lobe (you were scaling F; keep plain Fresnel here)
		float wSpec = Fwo;

		if (s->next() < wSpec) {
			// --- Specular (microfacet) ---
			float u1 = s->next(), u2 = s->next();
			float phi = 2.0f * M_PI * u1;
			float theta = atanf(alpha * sqrtf(u2 / (1.0f - u2)));
			float c = cosf(theta), st = sinf(theta);
			Vec3 mL(st * cosf(phi), st * sinf(phi), c);

			// reflect
			Vec3 wiL = woL - mL * (2.0f * Dot(woL, mL));
			if (wiL.z <= 0.0f) { pdf = 0.0f; f = Colour(0); return sd.frame.toWorld(wiL); }

			float F = ShadingHelper::fresnelDielectric(std::max(0.0f, Dot(wiL, mL)), intIOR, extIOR);
			float D = ShadingHelper::Dggx(mL, alpha);
			float G = ShadingHelper::Gggx(woL, wiL, alpha);

			Colour specColor = Colour(0.04f, 0.04f, 0.04f) + albedo->sample(sd.tu, sd.tv) * 0.08f;

			f = specColor * F * (G * D) /
				(4.0f * std::max(EPSILON, fabsf(woL.z)) * std::max(EPSILON, fabsf(wiL.z)));

			float pdfSpec = (D * std::max(0.0f, mL.z)) /
				(4.0f * std::max(EPSILON, fabsf(Dot(woL, mL))));
			pdf = wSpec * pdfSpec;

			return sd.frame.toWorld(wiL);
		}
		else {
			// --- Diffuse lobe ---
			Vec3 wiL = SamplingDistributions::cosineSampleHemisphere(s->next(), s->next());
			if (wiL.z <= 0.0f) { pdf = 0.0f; f = Colour(0); return sd.frame.toWorld(wiL); }

			f = albedo->sample(sd.tu, sd.tv) / M_PI;
			float pdfDiff = wiL.z / M_PI;

			pdf = (1.0f - wSpec) * pdfDiff;
			return sd.frame.toWorld(wiL);
		}
	}

	Colour evaluate(const ShadingData& sd, const Vec3& wi)
	{
		Vec3 woL = sd.frame.toLocal(sd.wo);
		Vec3 wiL = sd.frame.toLocal(wi);
		if (woL.z <= 0.0f || wiL.z <= 0.0f) return Colour(0);

		// specular
		Vec3 hL = (wiL + woL).normalize();
		float F = ShadingHelper::fresnelDielectric(std::max(0.0f, Dot(wiL, hL)), intIOR, extIOR);
		float D = ShadingHelper::Dggx(hL, alpha);
		float G = ShadingHelper::Gggx(woL, wiL, alpha);
		Colour specColor = Colour(0.04f, 0.04f, 0.04f) + albedo->sample(sd.tu, sd.tv) * 0.08f;
		Colour fs = specColor * F * (G * D) /
			(4.0f * std::max(EPSILON, fabsf(woL.z)) * std::max(EPSILON, fabsf(wiL.z)));

		// diffuse
		Colour fd = albedo->sample(sd.tu, sd.tv) / M_PI;

		return fs + fd;
	}

	float PDF(const ShadingData& sd, const Vec3& wi)
	{
		Vec3 woL = sd.frame.toLocal(sd.wo);
		Vec3 wiL = sd.frame.toLocal(wi);
		if (woL.z <= 0.0f || wiL.z <= 0.0f) return 0.0f;

		float wSpec = ShadingHelper::fresnelDielectric(std::max(0.0f, woL.z), intIOR, extIOR);

		// specular pdf
		Vec3 hL = (wiL + woL).normalize();
		float D = ShadingHelper::Dggx(hL, alpha);
		float pdfSpec = (D * std::max(0.0f, hL.z)) /
			(4.0f * std::max(EPSILON, fabsf(Dot(woL, hL))));

		// diffuse pdf
		float pdfDiff = wiL.z / M_PI;

		return wSpec * pdfSpec + (1.0f - wSpec) * pdfDiff;
	}

	float alphaToPhongExponent()
	{
		return (2.0f / SQ(std::max(alpha, 0.001f))) - 2.0f;
	}

	bool isPureSpecular()
	{
		return false;
	}
	bool isTwoSided()
	{
		return true;
	}
	float mask(const ShadingData& shadingData)
	{
		return albedo->sampleAlpha(shadingData.tu, shadingData.tv);
	}
	bool firstHitAlbedo(const ShadingData& sd, Colour& out) const override
	{
		out = albedo ? albedo->sample(sd.tu, sd.tv) : Colour(0.f);
		return true;
	}
};

class LayeredBSDF : public BSDF
{
public:
	BSDF* base;
	Colour sigmaa;
	float thickness;
	float intIOR;
	float extIOR;
	LayeredBSDF() = default;
	LayeredBSDF(BSDF* _base, Colour _sigmaa, float _thickness, float _intIOR, float _extIOR)
	{
		base = _base;
		sigmaa = _sigmaa;
		thickness = _thickness;
		intIOR = _intIOR;
		extIOR = _extIOR;
	}
	Vec3 sample(const ShadingData& shadingData, Sampler* sampler, Colour& reflectedColour, float& pdf)
	{
		// Add code to include layered sampling
		Vec3 wi = base->sample(shadingData, sampler, reflectedColour, pdf);

		float cosTheta = std::max(abs(Dot(shadingData.sNormal, wi)), 1e-4f);
		Colour attenuation(
			exp(-sigmaa.r * thickness / cosTheta),
			exp(-sigmaa.g * thickness / cosTheta),
			exp(-sigmaa.b * thickness / cosTheta)
		);

		reflectedColour = Colour(
			reflectedColour.r * attenuation.r,
			reflectedColour.g * attenuation.g,
			reflectedColour.b * attenuation.b
		);

		return wi;
		
	}
	Colour evaluate(const ShadingData& shadingData, const Vec3& wi)
	{
		// Add code for evaluation of layer
		Colour baseEval = base->evaluate(shadingData, wi);

		float cosTheta = fabs(Dot(shadingData.sNormal, wi));
		float F = ShadingHelper::fresnelDielectric(cosTheta, intIOR, extIOR);

		Colour attenuation(
			exp(-sigmaa.r * thickness / std::max(abs(Dot(shadingData.sNormal, wi)), 1e-4f)),
			exp(-sigmaa.g * thickness / std::max(abs(Dot(shadingData.sNormal, wi)), 1e-4f)),
			exp(-sigmaa.b * thickness / std::max(abs(Dot(shadingData.sNormal, wi)), 1e-4f))
		);

		return Colour(
			baseEval.r * (1.0f - F) * attenuation.r,
			baseEval.g * (1.0f - F) * attenuation.g,
			baseEval.b * (1.0f - F) * attenuation.b
		);
	}
	float PDF(const ShadingData& shadingData, const Vec3& wi)
	{
		// Add code to include PDF for sampling layered BSDF
		return base->PDF(shadingData, wi);
	}
	bool isPureSpecular()
	{
		return base->isPureSpecular();
	}
	bool isTwoSided()
	{
		return true;
	}
	float mask(const ShadingData& shadingData)
	{
		return base->mask(shadingData);
	}

};
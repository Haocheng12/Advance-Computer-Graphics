#pragma once

#include "Core.h"
#include "Sampling.h"
#include "Geometry.h"
#include "Imaging.h"
#include "Materials.h"
#include "Lights.h"
#include "Scene.h"
#include "GamesEngineeringBase.h"
#include <thread>
#include <functional>
#include <random>
#include <algorithm>
#include "oidn.hpp"
#include <mutex>

struct Tile {
	int x0, y0, x1, y1;   // inclusive [x0,x1), [y0,y1)
	int sppAccum = 0;     // samples accumulated so far
	float error = 1.0f;   // updated by adaptive pass
};

class RayTracer
{
public:
	Scene* scene;
	GamesEngineeringBase::Window* canvas;
	Film* film;
	MTRandom *samplers;
	AdaptiveTileSampler* adaptiveSamplers;  // Add adaptive samplers
	std::thread **threads;
	int numProcs;
	int samplesPerThread;
	std::vector<std::vector<VPL>> threadVpls;  // Per-thread VPL storage
	std::mutex filmMutex;
	// --- adaptive persistent state ---
	bool   adaptiveActive = false;
	int    adaptivePass = 0;
	int    adaptiveSppPerPass = 1;
	int    adaptiveMaxTileSPP = 256;
	int    adaptiveMaxPasses = 200;
	float  adaptiveErrThresh = 0.015f;
	int    adaptiveTileSize = 8;
	// --- Instant Radiosity shared state ---
	std::vector<VPL> allVPLs;     // merged VPLs from all threads (read-only while rendering)
	int vplPerThread = 128;       // tweak: more VPLs => smoother indirect

	std::vector<Tile> tilesAll;
	std::vector<Tile> tilesActive;
	// ---- Denoiser toggles ----
	bool denoiserEnabled = true;   // master on/off
	bool denoiserUseGuides = false;   // albedo/normal AOVs
	int  denoiseMinSPP = 8;       // only denoise after this SPP

	void setDenoiser(bool enabled, bool useGuides = false, int minSPP = 8) {
		denoiserEnabled = enabled;
		denoiserUseGuides = useGuides;
		denoiseMinSPP = minSPP;
	}
	void init(Scene* _scene, GamesEngineeringBase::Window* _canvas)
	{
		scene = _scene;
		canvas = _canvas;
		film = new Film();
		unsigned int W = scene->camera.width ? (unsigned int)scene->camera.width : (unsigned int)canvas->getWidth();
		unsigned int H = scene->camera.height ? (unsigned int)scene->camera.height : (unsigned int)canvas->getHeight();
		film->init(W, H, new BoxFilter());

		SYSTEM_INFO sysInfo;
		GetSystemInfo(&sysInfo);
		numProcs = sysInfo.dwNumberOfProcessors;
		threads = new std::thread*[numProcs];
		samplers = new MTRandom[numProcs];
		for (int i = 0; i < numProcs; ++i) {
			// any simple distinct seed per thread works
			samplers[i] = MTRandom(1337u + 7477u * i);
		}

		adaptiveSamplers = new AdaptiveTileSampler[numProcs];  // Initialize adaptive samplers
		for (int i = 0; i < numProcs; i++) {
			adaptiveSamplers[i].init(scene->camera.width, scene->camera.height);
		}
		threadVpls.resize(numProcs);  // Initialize VPL storage for each thread
		clear();
	}
	void clear()
	{
		film->clear();
	}
	void buildVPLs(int KperThread) {
		// 1) trace per-thread VPL sets in parallel
		for (int t = 0; t < numProcs; ++t) {
			threads[t] = new std::thread([&, t]() {
				traceVPLs(&samplers[t], KperThread, t);
				});
		}
		for (int t = 0; t < numProcs; ++t) {
			threads[t]->join();
			delete threads[t];
		}

		// 2) merge into one shared list
		allVPLs.clear();
		size_t total = 0;
		for (int t = 0; t < numProcs; ++t) total += threadVpls[t].size();
		allVPLs.reserve(total);
		for (int t = 0; t < numProcs; ++t)
			allVPLs.insert(allVPLs.end(), threadVpls[t].begin(), threadVpls[t].end());
	}

	void beginAdaptive()
	{
		// init per-pixel stats once
		film->initAdaptive();

		// build full tile list once
		tilesAll.clear();
		tilesActive.clear();

		for (int y = 0; y < (int)film->height; y += adaptiveTileSize)
			for (int x = 0; x < (int)film->width; x += adaptiveTileSize)
				tilesAll.push_back({ x, y,
					min(x + adaptiveTileSize, (int)film->width),
					min(y + adaptiveTileSize, (int)film->height) });

		tilesActive = tilesAll;
		adaptivePass = 0;
		adaptiveActive = true;
	}
	void renderAdaptiveStep(int renderMethod)
	{
		if (!adaptiveActive) beginAdaptive();
		// If we're rendering IR this pass, build the shared VPL set first
		if (renderMethod ==2) {
			buildVPLs(vplPerThread);
			printf("#VPLs built: %zu\n", allVPLs.size());
		}

		// randomize tile order to reduce blockiness
		static thread_local std::mt19937 rng{ 1234567u + adaptivePass };
		std::shuffle(tilesActive.begin(), tilesActive.end(), rng);

		std::atomic<int> next(0);
		auto worker = [&](int tid) {
			int i;
			while ((i = next.fetch_add(1)) < (int)tilesActive.size()) {
				renderTileMT(tilesActive[i], adaptiveSppPerPass, renderMethod, tid);
			}
			};

		for (int t = 0; t < numProcs; ++t) threads[t] = new std::thread(worker, t);
		for (int t = 0; t < numProcs; ++t) { threads[t]->join(); delete threads[t]; }

		// bump SPP once per pass
		for (int k = 0; k < adaptiveSppPerPass; ++k) film->incrementSPP();

		// update errors and keep only tiles that still need work
		std::vector<Tile> nextActive;
		nextActive.reserve(tilesActive.size());
		for (Tile& T : tilesActive) {
			T.sppAccum += adaptiveSppPerPass;
			const int minTileSPP = 16; // or 32
			if (T.sppAccum < minTileSPP) {
				nextActive.push_back(T);
				continue;
			}
			T.error = film->tileError(T.x0, T.y0, T.x1, T.y1);
			if (T.error > adaptiveErrThresh && T.sppAccum < adaptiveMaxTileSPP)
				nextActive.push_back(T);
		}
		tilesActive.swap(nextActive);

		// one pass done
		adaptivePass++;

		// present this pass
		for (unsigned int y = 0; y < film->height; ++y)
			for (unsigned int x = 0; x < film->width; ++x) {
				unsigned char r, g, b;
				film->tonemapPreview((int)x, (int)y, r, g, b);
				canvas->draw((int)x, (int)y, r, g, b);
			}
		canvas->present();

		// stop when done or when max passes reached
		if (tilesActive.empty() || adaptivePass >= adaptiveMaxPasses)
			adaptiveActive = false;
	}
	void denoiseAndPresent(bool useGuides)
	{
		// 1) Export linear HDR + AOVs
		std::vector<float> color, albedo, normal;
		film->getHDRColorBuffer(color);
		film->getAlbedoBuffer(albedo);
		film->getNormalBuffer(normal);

		std::vector<float> out;
		out.resize(color.size());

		// 2) OIDN setup
		oidn::DeviceRef device = oidn::newDevice();
		device.commit();

		//oidn::FilterRef filter = device.newFilter("RT"); // path traced images
		//filter.setImage("color", color.data(), oidn::Format::Float3, film->width, film->height);
		//filter.setImage("albedo", albedo.data(), oidn::Format::Float3, film->width, film->height);
		//filter.setImage("normal", normal.data(), oidn::Format::Float3, film->width, film->height);
		//filter.setImage("output", out.data(), oidn::Format::Float3, film->width, film->height);
		//filter.set("hdr", true);
		//filter.commit();

		//filter.execute();
		oidn::FilterRef filter = device.newFilter("RT");
		filter.setImage("color", color.data(), oidn::Format::Float3, film->width, film->height);
		filter.setImage("output", out.data(), oidn::Format::Float3, film->width, film->height);

		// Critical settings for HDR denoising
		filter.set("hdr", true);
		filter.set("srgb", false); // Input is linear, not sRGB
		filter.set("cleanAux", true); // Clean auxiliary buffers

		if (useGuides && !albedo.empty() && !normal.empty()) {
			filter.setImage("albedo", albedo.data(), oidn::Format::Float3, film->width, film->height);
			filter.setImage("normal", normal.data(), oidn::Format::Float3, film->width, film->height);
		}

		filter.commit();
		filter.execute();
		// (optional) error check
		const char* err = nullptr;
		if (device.getError(err) != oidn::Error::None) {
			printf("error");
			return;
		}



		// 3) Tonemap + present 'out'
		for (unsigned int y = 0; y < film->height; ++y) {
			for (unsigned int x = 0; x < film->width; ++x) {
				const size_t i = (size_t(y) * size_t(film->width) + size_t(x)) * 3;
				Colour c(out[i + 0], out[i + 1], out[i + 2]);

				// same tone mapper as your Film::tonemap (Reinhard + gamma)
				c = c / (Colour(1.0f, 1.0f, 1.0f) + c);
				unsigned char r = (unsigned char)min(255.0f, powf(max(c.r, 0.0f), 1.0f / 2.2f) * 255.0f);
				unsigned char g = (unsigned char)min(255.0f, powf(max(c.g, 0.0f), 1.0f / 2.2f) * 255.0f);
				unsigned char b = (unsigned char)min(255.0f, powf(max(c.b, 0.0f), 1.0f / 2.2f) * 255.0f);
				canvas->draw((int)x, (int)y, r, g, b);
			}
		}
		canvas->present();
	}

	Colour clamp(const Colour& col, float maxValue)
	{
		return Colour(
			min(col.r, maxValue),
			min(col.g, maxValue),
			min(col.b, maxValue)
		);
	}
	inline float powerHeuristic(float a, float b) {
		float a2 = a * a, b2 = b * b;
		return (a2) / max(a2 + b2, EPSILON);
	}

	//Colour computeDirect(ShadingData shadingData, Sampler* sampler)
	//{
	//	if (shadingData.bsdf->isPureSpecular() == true)
	//	{
	//		return Colour(0.0f, 0.0f, 0.0f);
	//	}
	//	// Sample a light
	//	float pmf;
	//	Light* light = scene->sampleLight(sampler, pmf);
	//	// Sample a point on the light
	//	float pdf;
	//	Colour emitted;
	//	Vec3 p = light->sample(shadingData, sampler, emitted, pdf);
	//	if (light->isArea())
	//	{
	//		// Calculate GTerm with proper distance attenuation
	//		Vec3 wi = p - shadingData.x;
	//		float distance = wi.length();
	//		float attenuation = 1.0f / (distance * distance);  // Inverse square law
	//		wi = wi.normalize();
	//		float GTerm = (max(Dot(wi, shadingData.sNormal), 0.0f) * 
	//					  max(-Dot(wi, light->normal(shadingData, wi)), 0.0f)) * attenuation;
	//		
	//		if (GTerm > 0)
	//		{
	//			// Trace
	//			if (scene->visible(shadingData.x, p))
	//			{
	//				// Shade with energy conservation
	//				Colour result = shadingData.bsdf->evaluate(shadingData, wi) * emitted * GTerm / (pmf * pdf);
	//				
	//				return result;
	//			}
	//		}
	//	}
	//	else
	//	{
	//		// Calculate GTerm for non-area lights
	//		Vec3 wi = p;
	//		float GTerm = max(Dot(wi, shadingData.sNormal), 0.0f);
	//		if (GTerm > 0)
	//		{
	//			// Trace
	//			if (scene->visible(shadingData.x, shadingData.x + (p * 10000.0f)))
	//			{
	//				// Shade with energy conservation
	//				Colour result = shadingData.bsdf->evaluate(shadingData, wi) * emitted * GTerm / (pmf * pdf);
	//				float maxComponent = max(max(result.r, result.g), result.b);
	//				if (maxComponent > 1.0f) {
	//					result = result / maxComponent;
	//				}
	//				return result;
	//			}
	//		}
	//	}
	//	return Colour(0.0f, 0.0f, 0.0f);
	//}


	Colour computeDirect(const ShadingData& sd, Sampler* s)
	{
		// No NEE on delta bsdfs (no finite BRDF to evaluate)
		if (sd.bsdf->isPureSpecular()) return Colour(0);

		// 1) pick one light
		float pmf = 0.0f;
		Light* L = scene->sampleLight(s, pmf);
		if (!L || pmf <= 0.0f) return Colour(0);

		Colour Lo(0);

		// ---------- Light-sampled ----------
		// ---------- Light-sampled ----------
		{
			Colour Le;
			float  pdfL = 0.0f;
			Vec3   wi = L->sample(sd, s, Le, pdfL);  // for area: returns direction to a sampled point
			if (pdfL > 0.0f) {
				float cosS = max(0.0f, Dot(sd.sNormal, wi));
				if (cosS > 0.0f) {
					bool vis = false;
					if (L->isArea()) {
						// Visibility: does the first hit along wi equal the sampled emitter triangle?
						AreaLight* area = static_cast<AreaLight*>(L);
						Ray  sr(sd.x + sd.sNormal * EPSILON, wi);
						auto h = scene->traverse(sr);
						vis = (h.t < FLT_MAX) && (&scene->triangles[h.ID] == area->triangle);
					}
					else {
						// Environment: clear ray to infinity
						vis = scene->visible(sd.x, sd.x + wi * 1e6f);
					}

					if (vis) {
						//float pL = pmf * L->PDF(sd, wi);    // light pdf in solid angle
						float pL = pmf * pdfL;
						float pF = sd.bsdf->PDF(sd, wi);    // bsdf pdf
						float w = powerHeuristic(pL, pF);

						Colour f = sd.bsdf->evaluate(sd, wi); // BRDF only
						Lo =Lo+(  f * w *Le * (cosS / max(pL, EPSILON)));
					}
				}
			}
		}


		// ---------- BSDF-sampled ----------
		{
			Colour f;
			float  pF = 0.0f;
			Vec3   wi = sd.bsdf->sample(sd, s, f, pF);
			if (pF > 0.0f) {
				float cosS = max(0.0f, Dot(sd.sNormal, wi));
				if (cosS > 0.0f) {
					if (L->isArea()) {
						// Only count if this direction actually hits this emitter
						Ray shadow(sd.x + sd.sNormal * EPSILON, wi);
						auto hit = scene->traverse(shadow);
						if (hit.t < FLT_MAX) {
							// Look up the material of the hit triangle via the Scene
							const Triangle& tri = scene->triangles[hit.ID];
							BSDF* mat = scene->materials[tri.materialIndex];

							if (mat->isLight()) {
								// Only count if this is the SAME emitter we chose for MIS
								if (L->isArea()) {
									AreaLight* area = static_cast<AreaLight*>(L);
									if (area->triangle == &scene->triangles[hit.ID]) {
										float pL = pmf * L->PDF(sd, wi);               // light pdf in solid angle
										float w = powerHeuristic(pF, pL);
										Colour Le = L->evaluate(wi);
										if (Le.Lum() > 0.0f && scene->visible(sd.x, shadow.at(hit.t))) {
											Lo =Lo+(  f *w * Le * (cosS / max(pF, EPSILON)));
										}
									}
								}
							}
						}

					}
					else {
						// Environment
						float pL = pmf * L->PDF(sd, wi);
						float w = powerHeuristic(pF, pL);
						Colour Le = L->evaluate(wi);
						if (Le.Lum() > 0.0f && scene->visible(sd.x, sd.x + wi * 1e6f)) {
							Lo = Lo + (f * w * Le * (cosS / max(pF, EPSILON)));
						}
					}
				}
			}
		}

		return Lo;
	}


	Colour pathTrace(Ray& r, Colour& pathThroughput, int depth, Sampler* sampler, bool canHitLight, Colour* firstAlbedo,
		Vec3* firstNormal)
	{
		IntersectionData intersection = scene->traverse(r);
		ShadingData shadingData = scene->calculateShadingData(intersection, r);
		bool recordedAOV = false;
		if (shadingData.t < FLT_MAX)
		{
			if (shadingData.bsdf->isLight())
			{
				if (canHitLight == true)
				{
					return pathThroughput * shadingData.bsdf->emit(shadingData, shadingData.wo);
				}
				else
				{
					return Colour(0.0f, 0.0f, 0.0f);
				}
			}
			Colour direct = pathThroughput * computeDirect(shadingData, sampler);
			// AFTER
			if (depth == 0 && !recordedAOV && firstAlbedo && firstNormal)
			{
				Colour base(0.f);
				if (shadingData.bsdf->firstHitAlbedo(shadingData, base)) {
					*firstAlbedo = base;
					*firstNormal = shadingData.gNormal;            // use normal only with diffuse albedo
				}
				else {
					*firstAlbedo = Colour(0.f);
					*firstNormal = Vec3(0.f, 0.f, 0.f);            // disable guides on specular
				}
				recordedAOV = true;
			}
			

			if (depth > 3)
			{
				float survivalProb = min(pathThroughput.Lum(), 0.95f);
				survivalProb = max(survivalProb, 0.1f); // Minimum 10% survival chance

				if (sampler->next() > survivalProb) {
					return direct;
				}
				pathThroughput = pathThroughput / survivalProb;
			}
			
			float russianRouletteProbability = min(pathThroughput.Lum(), 0.9f);
			if (sampler->next() < russianRouletteProbability)
			{
				pathThroughput = pathThroughput / russianRouletteProbability;
			}
			else
			{
				return direct;
			}
			
			// Use the material's sampling function instead of cosine sampling
			Colour bsdf;
			float pdf;
			Vec3 wi = shadingData.bsdf->sample(shadingData, sampler, bsdf, pdf);
			
			if (pdf <= 0.0f || (bsdf.r == 0.0f && bsdf.g == 0.0f && bsdf.b == 0.0f))
			{
				return direct;
			}
			
			//pathThroughput = pathThroughput * bsdf * fabsf(Dot(wi, shadingData.sNormal)) / pdf;
			
			const float cosI = max(0.0f, Dot(wi, shadingData.sNormal));

			if (shadingData.bsdf->isPureSpecular()) {
				// Delta: NO cosine, but DO divide by branch pdf (mirror=1, glass=F or 1-F)
				pathThroughput = pathThroughput * (bsdf / max(pdf, EPSILON));
			}
			else {
				if (cosI == 0.0f) return direct;
				pathThroughput = pathThroughput * (bsdf * (cosI / max(pdf, EPSILON)));
			}

			float energyLimit = (depth == 0) ? 100.0f : 20.0f;
			float maxComponent = max(max(pathThroughput.r, pathThroughput.g), pathThroughput.b);
			if (maxComponent > energyLimit) {
				pathThroughput = pathThroughput * (energyLimit / maxComponent);
			}
			
			Vec3 off = shadingData.bsdf->isPureSpecular() ? wi : shadingData.sNormal;
			r.init(shadingData.x + off * EPSILON, wi);

			return (direct + pathTrace(r, pathThroughput, depth + 1, sampler,
				shadingData.bsdf->isPureSpecular(),
				firstAlbedo, firstNormal));

		}
		return scene->background->evaluate(r.dir);
	}
	Colour direct(Ray& r, Sampler* sampler)
	{
		IntersectionData intersection = scene->traverse(r);
		ShadingData shadingData = scene->calculateShadingData(intersection, r);
		if (shadingData.t < FLT_MAX)
		{
			if (shadingData.bsdf->isLight())
			{
				return shadingData.bsdf->emit(shadingData, shadingData.wo);
			}
			return computeDirect(shadingData, sampler);
		}
		return Colour(0.0f, 0.0f, 0.0f);
	}
	Colour albedo(Ray& r)
	{
		IntersectionData intersection = scene->traverse(r);
		ShadingData shadingData = scene->calculateShadingData(intersection, r);
		if (shadingData.t < FLT_MAX)
		{
			if (shadingData.bsdf->isLight())
			{
				return shadingData.bsdf->emit(shadingData, shadingData.wo);
			}
			return shadingData.bsdf->evaluate(shadingData, Vec3(0, 1, 0));
		}
		return scene->background->evaluate(r.dir);
	}
	Colour viewNormals(Ray& r)
	{
		IntersectionData intersection = scene->traverse(r);
		if (intersection.t < FLT_MAX)
		{
			ShadingData shadingData = scene->calculateShadingData(intersection, r);
			return Colour(fabsf(shadingData.sNormal.x), fabsf(shadingData.sNormal.y), fabsf(shadingData.sNormal.z));
		}
		return Colour(0.0f, 0.0f, 0.0f);
	}
	// Renderer.h
	
	void connectToCamera(const Vec3& p, const Vec3& n, const Colour& throughput)
	{
		float px, py;
		if (!scene->camera.projectOntoCamera(p, px, py)) return;

		const Vec3 camP = scene->camera.origin;
		Vec3 wCam = camP - p;
		float dist2 = Dot(wCam, wCam);
		if (dist2 <= 0.0f) return;
		float dist = sqrtf(dist2);
		wCam =wCam/ dist;

		// cosines at emitter and camera
		float cosE = max(0.0f, Dot(n, wCam));
		float cosC = max(0.0f, Dot(scene->camera.viewDirection, -wCam));
		if (cosE == 0.0f || cosC == 0.0f) return;

		// visibility (offset to avoid self-hit)
		if (!scene->visible(p + n * EPSILON, camP)) return;

		const float We = 1.0f / scene->camera.Afilm;     // your simple pinhole importance
		const float G = (cosE * cosC) / dist2;
		
		Colour contrib = throughput * (We * G);
		std::lock_guard<std::mutex> lock(filmMutex);
		// if you added a mutex for light tracing, guard this write
		film->splatAdaptive(px, py, contrib);
	}

	// Surface → camera (uses BSDF toward the camera)
	void connectToCamera(const ShadingData& sd, const Colour& throughput)
	{
		
		float px, py;
		if (!scene->camera.projectOntoCamera(sd.x, px, py)) return;

		const Vec3 camP = scene->camera.origin;
		Vec3 wCam = camP - sd.x;
		float dist2 = Dot(wCam, wCam);
		if (dist2 <= 0.0f) return;
		float dist = sqrtf(dist2);
		wCam =wCam/ dist;

		float cosS = max(0.0f, Dot(sd.sNormal, wCam));
		float cosC = max(0.0f, Dot(scene->camera.viewDirection, -wCam));
		if (cosS == 0.0f || cosC == 0.0f) return;

		if (!scene->visible(sd.x + sd.sNormal * EPSILON, camP)) return;

		Colour f = sd.bsdf->evaluate(sd, wCam);          // BRDF; 0 for delta → fine
		const float We = 1.0f / scene->camera.Afilm;
		const float G = (cosS * cosC) / dist2;
		
		Colour contrib = throughput * f * (We * G);
		std::lock_guard<std::mutex> lock(filmMutex);
		film->splatAdaptive(px, py, contrib);
	}

	void lightTrace(Sampler* sampler)
	{
		float pmf = 0.f;
		Light* light = scene->sampleLight(sampler, pmf);
		if (!light || pmf <= 0.f) return;

		float pdfPosition = 0.f, pdfDirection = 0.f;
		Vec3  p = light->samplePositionFromLight(sampler, pdfPosition);
		if (pdfPosition <= 0.f) return;

		// --- 0-bounce: connect light point to camera ---
		// First handle direct connection to camera (no bounces)
		if (light->isArea()) {
			Vec3 wCam = (scene->camera.origin - p).normalize();
			Colour LeCam = light->evaluate(-wCam);        // ← use camera direction
			connectToCamera(p, light->normal({}, {}), LeCam / (pmf * pdfPosition));
		}


		// --- start path from light ---
		Vec3 wi = light->sampleDirectionFromLight(sampler, pdfDirection);
		Colour Le = light->evaluate(-wi);
		Colour pathThroughput = Le / (pmf * pdfPosition * pdfDirection);
		if (light->isArea()) {
			Vec3 nL = light->normal({}, {});                // geometric normal of the emitter
			float cosE = max(0.0f, Dot(nL, wi));
			pathThroughput = Le * cosE / (pmf * pdfPosition * pdfDirection);
			// if pdfDirection = cos/π, this simplifies to: pathThroughput = Le * π / (pmf * pdfPosition)
		}


		Ray r; r.init(p + wi * EPSILON, wi);
		lightTracePath(r, pathThroughput, sampler, light);
	}



	void lightTracePath(Ray& r, Colour pathThroughput, Sampler* sampler, Light* light)
	{
		const int MAX_DEPTH = 10;
		int depth = 0;

		while (depth < MAX_DEPTH)
		{
			IntersectionData intersection = scene->traverse(r);
			if (intersection.t == FLT_MAX) break;

			// Calculate shading data for the intersection point
			ShadingData shadingData = scene->calculateShadingData(intersection, r);
			
			// First handle direct visibility of the surface
			connectToCamera(shadingData, pathThroughput);

			// Russian roulette termination
			if (depth > 3)
			{
				float survivalProb = min(pathThroughput.Lum(), 0.95f);
				if (sampler->next() > survivalProb)
					break;
				pathThroughput = pathThroughput / survivalProb;
			}

			// Sample new direction
			Colour bsdf;
			float pdf;
			Vec3 wi = shadingData.bsdf->sample(shadingData, sampler, bsdf, pdf);
			
			if (pdf <= 0.0f || bsdf.Lum() <= 0.0f)
				break;

			// Update throughput with reduced indirect contribution
			const float cosTheta = max(0.0f, Dot(wi, shadingData.sNormal));
			if (shadingData.bsdf->isPureSpecular()) {
				pathThroughput = pathThroughput * (bsdf / max(pdf, EPSILON));
			}
			else {
				if (cosTheta == 0.0f) break;
				pathThroughput = pathThroughput * (bsdf * (cosTheta / max(pdf, EPSILON)));
			}

			
			// Stronger energy conservation for indirect bounces
			float energyLimit = (depth == 0) ? 30.0f : 5.0f;  // Allow more energy for direct visibility
			float maxComponent = max(max(pathThroughput.r, pathThroughput.g), pathThroughput.b);
			if (maxComponent > energyLimit)
				pathThroughput = pathThroughput * (energyLimit / maxComponent);

			// Update ray for next bounce
			Vec3 off = shadingData.bsdf->isPureSpecular() ? wi : shadingData.sNormal;
			r.init(shadingData.x + off * EPSILON, wi);

			depth++;
		}
	}

	// Render one tile with 'sppPerPass' samples per pixel.
// threadID is used to pick a per-thread sampler from 'samplers[]'.
	void renderTileMT(const Tile& T, int sppPerPass, int renderMethod, int threadID)
	{
		Sampler* sampler = &samplers[threadID];

		for (int y = T.y0; y < T.y1; ++y) {
			for (int x = T.x0; x < T.x1; ++x) {
				for (int s = 0; s < sppPerPass; ++s) {
					// jittered pixel position (Camera::generateRay expects pixel coords)
					float px = x + sampler->next();
					float py = y + sampler->next();

					Ray ray = scene->camera.generateRay(px, py);

					Colour albedoFH(0.f); Vec3 normalFH(0.f, 0.f, 0.f);
					Colour col;
					if (renderMethod == 0) {
						col = direct(ray, sampler);
					}
					else if (renderMethod == 2) {
						col = instantRadiosity(ray, sampler, threadID);
					}
					else {
						Colour pathThroughput(1.f, 1.f, 1.f);
						col = pathTrace(ray, pathThroughput, 0, sampler,true,
							&albedoFH, &normalFH);
					}
					// ... after you've computed `col`
					

					// Better firefly clamping with debug
					auto fix = [](float v) {
						if (!std::isfinite(v)) return 0.0f;
						if (v < 0.0f) return 0.0f;
						if (v > 1e6f) return 1e6f;
						return v;
						};

					col.r = fix(col.r);
					col.g = fix(col.g);
					col.b = fix(col.b);

					// Aggressive firefly clamping
					float maxComponent = max(max(col.r, col.g), col.b);
					if (maxComponent > 100.0f) {
						col = col * (100.0f / maxComponent);
					}

					// Debug: track extremely bright pixels
					if (maxComponent > 1000.0f) {
						printf("Firefly at (%d,%d): %.1f (clamped)\n", x, y, maxComponent);
					}

					film->splatAdaptive(px, py, col);
					film->splatAOVFirstHit((int)x, (int)y, albedoFH, normalFH);
				}

				// Optional live preview (cheap tonemap + draw)
				
			}
		}
	}
	void renderAdaptiveMT(int sppPerPass, int maxTileSPP, float errorThreshold, int maxPasses, int renderMethod)
	{
		// Ensure Film has buffers for adaptive stats
		film->initAdaptive();

		// Build full tile list once
		const int tileSize = 32;
		std::vector<Tile> tiles;
		for (int y = 0; y < (int)film->height; y += tileSize)
			for (int x = 0; x < (int)film->width; x += tileSize)
				tiles.push_back({ x, y, min(x + tileSize, (int)film->width),
									   min(y + tileSize, (int)film->height) });

		// Start with all tiles active
		std::vector<Tile> active = tiles;

		const int totalThreads = numProcs;

		for (int pass = 0; pass < maxPasses && !active.empty(); ++pass) {

			// Randomize tile order this pass – reduces visible “big blocks”
			static thread_local std::mt19937 rng{ 1234567u };
			std::shuffle(active.begin(), active.end(), rng);

			std::atomic<int> next(0);

			auto worker = [&](int threadID) {
				int i;
				while ((i = next.fetch_add(1)) < (int)active.size()) {
					renderTileMT(active[i], sppPerPass, renderMethod, threadID);
				}
				};

			for (int t = 0; t < totalThreads; ++t)
				threads[t] = new std::thread(worker, t);
			for (int t = 0; t < totalThreads; ++t) {
				threads[t]->join();
				delete threads[t];
			}

			// We added sppPerPass samples this frame
			for (int k = 0; k < sppPerPass; ++k)
				film->incrementSPP();

			// Update each tile's spp + error, and build the next active set
			std::vector<Tile> nextActive;
			nextActive.reserve(active.size());
			for (Tile& T : active) {
				T.sppAccum += sppPerPass;
				T.error = film->tileError(T.x0, T.y0, T.x1, T.y1);

				if (T.error > errorThreshold && T.sppAccum < maxTileSPP)
					nextActive.push_back(T);  // keep sampling this tile
			}

			active.swap(nextActive);

			// (Optional) show pass progress / redraw UI here
			
			// (If your windowing system needs it, call canvas->present() / swap-buffers here.)
			// ---- PRESENT once per pass (on main thread, after threads joined) ----
			// ---- PRESENT once per pass ----
			if (denoiserEnabled && film->SPP >= denoiseMinSPP) {
				denoiseAndPresent(denoiserUseGuides);
			}
			else {
				for (unsigned int y = 0; y < film->height; ++y)
					for (unsigned int x = 0; x < film->width; ++x) {
						unsigned char r, g, b;
						film->tonemapPreview((int)x, (int)y, r, g, b);
						canvas->draw((int)x, (int)y, r, g, b);
					}
				canvas->present();
			}

		}
	}
	void presentFrame()
	{
		// Tonemap + copy film to the window’s CPU backbuffer
		for (unsigned int y = 0; y < film->height; ++y)
			for (unsigned int x = 0; x < film->width; ++x)
			{
				unsigned char r, g, b;
				film->tonemapPreview((int)x, (int)y, r, g, b);
				canvas->draw((int)x, (int)y, r, g, b);
			}

		// Now actually show it
		canvas->present();
		
	}

	void render(int renderMethod)
	{
		film->useLightTracing = (renderMethod == 3);

		// Optional: reset any per-thread adaptive samplers you keep
		if (renderMethod == 1) {
			for (int i = 0; i < numProcs; ++i)
				adaptiveSamplers[i].reset();
		}
		if (renderMethod == 2) {
			denoiserEnabled = false;
		}

		if (renderMethod == 3) {
			// -------- Light tracing (bidirectional VPL-ish) --------
			samplesPerThread = 20000;
			film->initAdaptive();
			// launch
			for (int i = 0; i < numProcs; ++i) {
				threads[i] = new std::thread([this, i]() {
					for (int j = 0; j < samplesPerThread; ++j)
						lightTrace(&samplers[i]);
					});
			}
			// inside render(renderMethod == 3) after/joining LT threads, or before them:
			for (int y = 0; y < film->height; ++y)
				for (int x = 0; x < film->width; ++x) {
					float px = x + samplers[0].next();
					float py = y + samplers[0].next();
					Ray ray = scene->camera.generateRay(px, py);
					Colour T(1);
					Colour col = pathTrace(ray, T, 0, &samplers[0], /*canHitLight=*/true, nullptr, nullptr);
					film->splatAdaptive(px, py, col);
				}

			// join BEFORE tonemapping/drawing
			for (int i = 0; i < numProcs; ++i) {
				threads[i]->join();
				delete threads[i];
			}

			// one “pass” completed -> bump SPP once (optional convention)
			film->incrementSPP();

			// present
			for (unsigned int y = 0; y < film->height; ++y) {
				for (unsigned int x = 0; x < film->width; ++x) {
					unsigned char r, g, b;
					film->tonemapPreview(x, y, r, g, b);
					canvas->draw(x, y, r, g, b);
				}
			}
		}
		else {
			adaptiveSppPerPass = 1;
			adaptiveMaxTileSPP = 200;
			adaptiveErrThresh = 0.01f;
			adaptiveMaxPasses = 200;
			adaptiveTileSize = 16;

			renderAdaptiveStep(renderMethod);
		}
	}

	
	int getSPP()
	{
		return film->SPP;
	}
	void saveHDR(std::string filename)
	{
		film->save(filename);
	}
	void savePNG(std::string filename)
	{
		stbi_write_png(filename.c_str(), canvas->getWidth(), canvas->getHeight(), 3, canvas->getBackBuffer(), canvas->getWidth() * 3);
	}
	void traceVPLs(Sampler* sampler, int N_VPLs, int threadID) {
		threadVpls[threadID].clear();
		
		// Increase number of VPLs from light sources
		const int lightVPLs = 64;
		const int bounceVPLs = N_VPLs;

		// First place VPLs directly on light sources
		for(int i = 0; i < lightVPLs; i++) {
			float pmf;
			Light* light = scene->sampleLight(sampler, pmf);
			if (!light) continue;

			float pdfPosition;
			Vec3 p = light->samplePositionFromLight(sampler, pdfPosition);
			Vec3 normal = light->normal(ShadingData(), Vec3(0,0,0));
			Colour Le = light->evaluate(-normal);

			if (light->isArea()) {
				VPL vpl;
				ShadingData lightData = {};
				lightData.x = p;
				lightData.sNormal = normal;
				lightData.bsdf = scene->materials[0];
				vpl.init(lightData, Le / (pmf * pdfPosition));
				threadVpls[threadID].push_back(vpl);
			}
		}

		// Then trace bounced VPLs
		for(int i = 0; i < bounceVPLs; i++) {
			float pmf;
			Light* light = scene->sampleLight(sampler, pmf);
			if (!light) continue;

			float pdfPosition, pdfDirection;
			Vec3 p = light->samplePositionFromLight(sampler, pdfPosition);
			Vec3 wi = light->sampleDirectionFromLight(sampler, pdfDirection);
			Colour Le = light->evaluate(-wi);
			Colour pathThroughput = Le / (pmf * pdfPosition * pdfDirection);
			if (light->isArea()) {
				Vec3 nL = light->normal({}, {});
				float cosE = max(0.0f, Dot(nL, wi));
				pathThroughput = Le * cosE / (pmf * pdfPosition * pdfDirection);
			}

			
			Ray r;
			r.init(p + (wi * EPSILON), wi);
			traceVPLPath(r, pathThroughput, sampler, threadID);
		}
	}

	void traceVPLPath(Ray& r, Colour pathThroughput, Sampler* sampler, int threadID) {
		const int MAX_DEPTH = 4;
		int depth = 0;

		while (depth < MAX_DEPTH) {
			IntersectionData intersection = scene->traverse(r);
			if (intersection.t == FLT_MAX) break;

			ShadingData shadingData = scene->calculateShadingData(intersection, r);
			
			// Only store VPLs on diffuse surfaces
			if (!shadingData.bsdf->isPureSpecular()) {
				VPL vpl;
				Colour scaledThroughput = pathThroughput;
				if (depth > 0) {
					scaledThroughput = scaledThroughput ;
				}
				vpl.init(shadingData, scaledThroughput);
				threadVpls[threadID].push_back(vpl);
			}

			// Sample new direction
			Colour bsdf;
			float pdf;
			Vec3 wi = shadingData.bsdf->sample(shadingData, sampler, bsdf, pdf);
			if (pdf <= 0) break;

			// Update throughput
			float cosI = max(0.0f, Dot(wi, shadingData.sNormal));
			if (shadingData.bsdf->isPureSpecular())
				pathThroughput = pathThroughput*(bsdf / max(pdf, EPSILON));
			else
				pathThroughput = pathThroughput*(bsdf * (cosI / max(pdf, EPSILON)));
			Vec3 off = shadingData.bsdf->isPureSpecular() ? wi : shadingData.sNormal;
			r.init(shadingData.x + off * EPSILON, wi);

			
		}
	}

	Colour computeVPLContribution(const ShadingData& sd) {
		// Skip IR on delta materials; camera path will handle them
		if (sd.bsdf->isPureSpecular()) return Colour(0.0f);

		Colour Lo(0.0f);

		for (const VPL& vpl : allVPLs) {
			Vec3 wi = vpl.shadingData.x - sd.x;
			float dist2 = Dot(wi, wi);
			if (dist2 <= 0.0f) continue;
			float dist = sqrtf(dist2);
			wi =wi/ dist;

			// robust visibility (offset both ends)
			if (!scene->visible(sd.x + sd.sNormal * EPSILON,
				vpl.shadingData.x + vpl.shadingData.sNormal * EPSILON))
				continue;

			float cosS = max(0.0f, Dot(sd.sNormal, wi));
			float cosV = max(0.0f, Dot(vpl.shadingData.sNormal, -wi));
			if (cosS == 0.0f || cosV == 0.0f) continue;

			// small radius to tame singularity
			const float radius = 0.1f;
			float G = (cosS * cosV) / (dist2 + radius * radius);

			Colour f = sd.bsdf->evaluate(sd, wi);  // only the surface BSDF
			Lo =Lo+ f * vpl.Le * G;
		}

		int n = (int)allVPLs.size();
		//if (n > 0) Lo =Lo * (1.0f / n);

		return Lo;
	}


	Colour instantRadiosity(Ray& r, Sampler* sampler, int threadID) {
		IntersectionData intersection = scene->traverse(r);
		if (intersection.t == FLT_MAX) {
			return scene->background->evaluate(r.dir);
		}

		ShadingData shadingData = scene->calculateShadingData(intersection, r);
		
		// Handle emissive surfaces
		if (shadingData.bsdf->isLight()) {
			return shadingData.bsdf->emit(shadingData, shadingData.wo);
		}

		// For specular surfaces (mirrors, glass), use path tracing
		if (shadingData.bsdf->isPureSpecular()) {
			Colour bsdf;
			float pdf;
			Vec3 wi = shadingData.bsdf->sample(shadingData, sampler, bsdf, pdf);
			if (pdf <= 0.0f) return Colour(0.0f, 0.0f, 0.0f);

			// Create new ray for specular bounce
			Ray specularRay;
			specularRay.init(shadingData.x + (wi * EPSILON), wi);
			
			// Trace specular bounce with path tracing
			Colour throughput(1.0f, 1.0f, 1.0f);
			return pathTrace(specularRay, throughput, 0, sampler,
				/*canHitLight=*/true,
				/*firstAlbedo=*/nullptr,
				/*firstNormal=*/nullptr) * bsdf / pdf;

		}

		// For diffuse and glossy surfaces, use VPL-based lighting
		Colour directLight = computeDirect(shadingData, sampler);
		Colour indirectLight = computeVPLContribution(shadingData);


		return directLight + indirectLight;
	}
};
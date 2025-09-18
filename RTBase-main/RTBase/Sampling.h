#pragma once

#include "Core.h"
#include <random>
#include <algorithm>
#include <vector>

class Sampler
{
public:
	virtual float next() = 0;
};

class MTRandom : public Sampler
{
public:
	std::mt19937 generator;
	std::uniform_real_distribution<float> dist;
	MTRandom(unsigned int seed = 1) : dist(0.0f, 1.0f)
	{
		generator.seed(seed);
	}
	float next()
	{
		return dist(generator);
	}
};

// Note all of these distributions assume z-up coordinate system
class SamplingDistributions
{
public:
	static Vec3 uniformSampleHemisphere(float r1, float r2)
	{
		// Add code here
		float z = r1;
		float r = sqrtf(std::max(0.0f, 1.0f - z * z));
		float phi = 2.0f * M_PI * r2;
		float x = r * cosf(phi);
		float y = r * sinf(phi);
		return Vec3(x, y, z);
	}
	static float uniformHemispherePDF(const Vec3 wi)
	{
		// Add code here
		return 1.0f / (2.0f * M_PI);
	}
	static Vec3 cosineSampleHemisphere(float r1, float r2)
	{
		// Add code here
		float theta = acosf(sqrtf(1.0f - r1));
		float phi = 2.0f * M_PI * r2;

		float x = sinf(theta) * cosf(phi);
		float y = sinf(theta) * sinf(phi);
		float z = cosf(theta);

		return Vec3(x, y, z);
	}
	static float cosineHemispherePDF(const Vec3 wi)
	{
		// Add code here
		return wi.z > 0 ? wi.z / M_PI : 0.0f;
	}
	static Vec3 uniformSampleSphere(float r1, float r2)
	{
		// Add code here
		float z = 1.0f - 2.0f * r1;
		float r = sqrtf(std::max(0.0f, 1.0f - z * z));
		float phi = 2.0f * M_PI * r2;
		float x = r * cosf(phi);
		float y = r * sinf(phi);
		return Vec3(x, y, z);
	}
	static float uniformSpherePDF(const Vec3& wi)
	{
		// Add code here
		return 1.0f / (4.0f * M_PI);
	}
};

class AdaptiveTileSampler : public Sampler {
private:
	int tileSize;
	int currentTileX;
	int currentTileY;
	int tilesX;
	int tilesY;
	std::vector<std::vector<int>> tileSamples;
	int samplesPerTile;
	MTRandom baseSampler;

public:
	AdaptiveTileSampler(int _tileSize = 32, int _samplesPerTile = 1) 
		: tileSize(_tileSize), samplesPerTile(_samplesPerTile) {
		currentTileX = 0;
		currentTileY = 0;
	}

	void init(int width, int height) {
		tilesX = (width + tileSize - 1) / tileSize;
		tilesY = (height + tileSize - 1) / tileSize;
		tileSamples.resize(tilesY, std::vector<int>(tilesX, 0));
	}

	float next() override {
		return baseSampler.next();
	}

	void incrementTileSamples(int tileX, int tileY) {
		tileSamples[tileY][tileX]++;
	}

	int getCurrentSamples(int tileX, int tileY) {
		return tileSamples[tileY][tileX];
	}

	void reset() {
		currentTileX = 0;
		currentTileY = 0;
		std::fill(tileSamples.begin(), tileSamples.end(), 
				 std::vector<int>(tilesX, 0));
	}
};

#pragma once

#include "Core.h"
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define __STDC_LIB_EXT1__
#include "stb_image_write.h"
#include<cmath>
// Stop warnings about buffer overruns if size is zero. Size should never be zero and if it is the code handles it.
#pragma warning( disable : 6386)

constexpr float texelScale = 1.0f / 255.0f;

class Texture
{
public:
	Colour* texels;
	float* alpha;
	int width;
	int height;
	int channels;
	void loadDefault()
	{
		width = 1;
		height = 1;
		channels = 3;
		texels = new Colour[1];
		texels[0] = Colour(1.0f, 1.0f, 1.0f);
	}
	void load(std::string filename)
	{
		alpha = NULL;
		if (filename.find(".hdr") != std::string::npos)
		{
			float* textureData = stbi_loadf(filename.c_str(), &width, &height, &channels, 0);
			if (width == 0 || height == 0)
			{
				loadDefault();
				return;
			}
			texels = new Colour[width * height];
			for (int i = 0; i < (width * height); i++)
			{
				texels[i] = Colour(textureData[i * channels], textureData[(i * channels) + 1], textureData[(i * channels) + 2]);
			}
			stbi_image_free(textureData);
			return;
		}
		unsigned char* textureData = stbi_load(filename.c_str(), &width, &height, &channels, 0);
		if (width == 0 || height == 0)
		{
			loadDefault();
			return;
		}
		texels = new Colour[width * height];
		for (int i = 0; i < (width * height); i++)
		{
			texels[i] = Colour(textureData[i * channels] / 255.0f, textureData[(i * channels) + 1] / 255.0f, textureData[(i * channels) + 2] / 255.0f);
		}
		if (channels == 4)
		{
			alpha = new float[width * height];
			for (int i = 0; i < (width * height); i++)
			{
				alpha[i] = textureData[(i * channels) + 3] / 255.0f;
			}
		}
		stbi_image_free(textureData);
	}
	Colour sample(const float tu, const float tv) const
	{
		Colour tex;
		float u = std::max(0.0f, fabsf(tu)) * width;
		float v = std::max(0.0f, fabsf(tv)) * height;
		int x = (int)floorf(u);
		int y = (int)floorf(v);
		float frac_u = u - x;
		float frac_v = v - y;
		float w0 = (1.0f - frac_u) * (1.0f - frac_v);
		float w1 = frac_u * (1.0f - frac_v);
		float w2 = (1.0f - frac_u) * frac_v;
		float w3 = frac_u * frac_v;
		x = x % width;
		y = y % height;
		Colour s[4];
		s[0] = texels[y * width + x];
		s[1] = texels[y * width + ((x + 1) % width)];
		s[2] = texels[((y + 1) % height) * width + x];
		s[3] = texels[((y + 1) % height) * width + ((x + 1) % width)];
		tex = (s[0] * w0) + (s[1] * w1) + (s[2] * w2) + (s[3] * w3);
		return tex;
	}
	float sampleAlpha(const float tu, const float tv) const
	{
		if (alpha == NULL)
		{
			return 1.0f;
		}
		float tex;
		float u = std::max(0.0f, fabsf(tu)) * width;
		float v = std::max(0.0f, fabsf(tv)) * height;
		int x = (int)floorf(u);
		int y = (int)floorf(v);
		float frac_u = u - x;
		float frac_v = v - y;
		float w0 = (1.0f - frac_u) * (1.0f - frac_v);
		float w1 = frac_u * (1.0f - frac_v);
		float w2 = (1.0f - frac_u) * frac_v;
		float w3 = frac_u * frac_v;
		x = x % width;
		y = y % height;
		float s[4];
		s[0] = alpha[y * width + x];
		s[1] = alpha[y * width + ((x + 1) % width)];
		s[2] = alpha[((y + 1) % height) * width + x];
		s[3] = alpha[((y + 1) % height) * width + ((x + 1) % width)];
		tex = (s[0] * w0) + (s[1] * w1) + (s[2] * w2) + (s[3] * w3);
		return tex;
	}
	~Texture()
	{
		delete[] texels;
		if (alpha != NULL)
		{
			delete alpha;
		}
	}
};

class ImageFilter
{
public:
	virtual float filter(const float x, const float y) const = 0;
	virtual int size() const = 0;
};

class BoxFilter : public ImageFilter
{
public:
	float filter(float x, float y) const
	{
		if (fabsf(x) < 0.5f && fabs(y) < 0.5f)
		{
			return 1.0f;
		}
		return 0;
	}
	int size() const
	{
		return 0;
	}
};

class Film
{
public:
	Colour* film;
	float* variance;
	unsigned int width;
	unsigned int height;
	int SPP;
	ImageFilter* filter;
	bool useLightTracing;

	// --- Adaptive sampling support ---------------------------------
	struct PixelAcc {
		Colour mean = Colour(0);   // running mean (RGB)
		Colour M2 = Colour(0);   // sum of squares of diffs
		uint32_t n = 0;           // sample count
	};

	std::vector<PixelAcc> adaptive;   // size = width * height
	

	inline void initAdaptive()
	{
		adaptive.assign(size_t(width) * size_t(height), PixelAcc());
	}
	inline void splatAdaptive(float x, float y, const Colour& sample)
	{
		// 1) Update the film accumulation (used by SPP-based outputs)
		splat(x, y, sample);             // <<— DO NOT delete this

		// 2) Update per-pixel adaptive stats (Welford)
		int ix = (int)x, iy = (int)y;
		if (ix < 0 || iy < 0 || ix >= (int)width || iy >= (int)height) return;

		PixelAcc& p = adaptive[size_t(iy) * size_t(width) + size_t(ix)];
		p.n++;
		Colour delta = sample - p.mean;
		p.mean = p.mean + (delta / float(p.n));
		Colour delta2 = sample - p.mean;
		p.M2 = p.M2 + (delta * delta2);
	}

	inline float tileError(int x0, int y0, int x1, int y1) const
	{
		double sum = 0.0;
		int count = 0;
		for (int y = y0; y < y1; ++y) {
			for (int x = x0; x < x1; ++x) {
				const PixelAcc& p = adaptive[size_t(y) * size_t(width) + size_t(x)];
				if (p.n < 2) continue; // no variance yet

				Colour var = p.M2 / float(p.n - 1);      // unbiased variance (RGB)
				float vL = 0.2126f * var.r + 0.7152f * var.g + 0.0722f * var.b;   // luminance var
				float mL = 0.2126f * p.mean.r + 0.7152f * p.mean.g + 0.0722f * p.mean.b;

				float rel = sqrtf(std::max(0.0f, vL)) / std::max(1e-3f, mL); // relative stddev
				sum += double(rel) * double(rel);
				++count;
			}
		}
		if (count == 0) return 1.0f; // no data yet → treat as high error
		return sqrtf(float(sum / count));
	}

	void splat(const float x, const float y, const Colour& L)
	{
		// Code to splat a smaple with colour L into the image plane using an ImageFilter
		float filterWeights[25];
		unsigned int indices[25];
		unsigned int used = 0;
		float total = 0;
		int size = filter->size();
		for (int i = -size; i <= size; i++) {
			for (int j = -size; j <= size; j++) {
				int px = (int)x + j;
				int py = (int)y + i;
				if (px >= 0 && px < width && py >= 0 && py < height) {
					indices[used] = (py * width) + px;
					filterWeights[used] = filter->filter(j, i); total += filterWeights[used];
					used++;
				}
			}
		}
		for (int i = 0; i < used; i++) {
			int idx = indices[i];
			float weight = filterWeights[i] / total;
			Colour oldColor = film[idx];
			film[idx] = film[idx] + (L * weight);
			
			// Update variance using Welford's online algorithm
			float n = (float)SPP + 1;
			Colour delta = L - oldColor;
			variance[idx] = ((n - 1) * variance[idx] + delta.r * delta.r + delta.g * delta.g + delta.b * delta.b) / n;
		}
	}
	void tonemapPreview(int x, int y,
		unsigned char& r, unsigned char& g, unsigned char& b,
		float exposure = 1.0f)
	{
		const size_t i = size_t(y) * size_t(width) + size_t(x);
		Colour c;
		if (!adaptive.empty() && i < adaptive.size() && adaptive[i].n > 0) {
			c = adaptive[i].mean;
		}
		else {
			uint32_t denom = std::max(1, SPP);   // <-- use SPP, do NOT read adaptive[i] here
			c = film[i] / float(denom);
		}
		// Same tone mapping as your current tonemap()
		c = c * exposure;
		c = c / (Colour(1.0f, 1.0f, 1.0f) + c);           // Reinhard
		r = (unsigned char)std::min(255.0f, powf(std::max(c.r, 0.0f), 1.0f / 2.2f) * 255.0f);
		g = (unsigned char)std::min(255.0f, powf(std::max(c.g, 0.0f), 1.0f / 2.2f) * 255.0f);
		b = (unsigned char)std::min(255.0f, powf(std::max(c.b, 0.0f), 1.0f / 2.2f) * 255.0f);
	}
	// Export linear HDR buffer for OIDN (Float3, row-major) – sanitized
	inline void getHDRColorBuffer(std::vector<float>& out) const
	{
		out.resize(size_t(width) * size_t(height) * 3);
		const float denom = std::max(1, SPP); // guard SPP==0
		for (size_t i = 0; i < size_t(width) * size_t(height); ++i) {
			Colour c = film[i] / denom;

			// sanitize (NaN/-inf/+inf → 0, clamp to a sane HDR range)
			auto fix = [](float v) {
				if (!(v == v) || !std::isfinite(v)) return 0.0f;
				if (v < 0.0f) return 0.0f;
				if (v > 1e4f) return 1e4f;
				return v;
				};
			c.r = fix(c.r); c.g = fix(c.g); c.b = fix(c.b);

			out[3 * i + 0] = c.r;
			out[3 * i + 1] = c.g;
			out[3 * i + 2] = c.b;
		}
	}

	inline void getAlbedoBuffer(std::vector<float>& out) const
	{
		out.resize(size_t(width) * size_t(height) * 3);
		for (size_t i = 0; i < size_t(width) * size_t(height); ++i) {
			Colour c = (aovAlbedo.empty() || aovAlbedo[i].n == 0) ? Colour(0.f) : aovAlbedo[i].mean;
			out[3 * i + 0] = c.r; out[3 * i + 1] = c.g; out[3 * i + 2] = c.b;
		}
	}
	inline void getNormalBuffer(std::vector<float>& out) const
	{
		out.resize(size_t(width) * size_t(height) * 3);
		for (size_t i = 0; i < size_t(width) * size_t(height); ++i) {
			Colour c = (aovNormal.empty() || aovNormal[i].n == 0) ? Colour(0.f) : aovNormal[i].mean;
			out[3 * i + 0] = c.r; out[3 * i + 1] = c.g; out[3 * i + 2] = c.b;
		}
	}

	void tonemap(int x, int y, unsigned char& r, unsigned char& g, unsigned char& b, float exposure = 1.0f)
	{
		// Get the pixel color
		Colour pixel = film[y * width + x];
		
		// Normalize by SPP first
		float denom = std::max(1, SPP);
		pixel = pixel / float(denom);
		
		// Apply exposure
		pixel = pixel * exposure;
		
		// Reinhard tone mapping
		pixel = pixel / (Colour(1.0f,1.0f,1.0f) + pixel);
		
		// Gamma correction and convert to 8-bit
		r = std::min(powf(std::max(pixel.r, 0.0f), 1.0f / 2.2f) * 255.0f, 255.0f);
		g = std::min(powf(std::max(pixel.g, 0.0f), 1.0f / 2.2f) * 255.0f, 255.0f);
		b = std::min(powf(std::max(pixel.b, 0.0f), 1.0f / 2.2f) * 255.0f, 255.0f);
	}
	// Do not change any code below this line
	void init(int _width, int _height, ImageFilter* _filter)
	{
		width = _width;
		height = _height;
		film = new Colour[width * height];
		variance = new float[width * height];
		clear();
		filter = _filter;
		initAOVs();
	}
	void clear()
	{
		memset(film, 0, width * height * sizeof(Colour));
		memset(variance, 0, width * height * sizeof(float));
		SPP = 0;
		clearAOVs();
	}
	void incrementSPP()
	{
		SPP++;
	}
	void save(std::string filename)
	{
		Colour* hdrpixels = new Colour[width * height];
		for (unsigned int i = 0; i < (width * height); i++)
		{
			hdrpixels[i] = film[i] / (float)SPP;
		}
		stbi_write_hdr(filename.c_str(), width, height, 3, (float*)hdrpixels);
		delete[] hdrpixels;
	}
	~Film()
	{
		delete[] film;
		delete[] variance;
	}

	// --- OIDN AOVs ------------------------------------------------------
	struct AOVAcc {
		Colour mean = Colour(0.f); // running mean (RGB)
		uint32_t n = 0;            // sample count
	};
	std::vector<AOVAcc> aovAlbedo;         // first-hit albedo
	std::vector<AOVAcc> aovNormal;         // first-hit world normal (XYZ in [-1, 1])

	inline void initAOVs()
	{
		aovAlbedo.assign(size_t(width) * size_t(height), AOVAcc());
		aovNormal.assign(size_t(width) * size_t(height), AOVAcc());
	}

	inline void clearAOVs()
	{
		std::fill(aovAlbedo.begin(), aovAlbedo.end(), AOVAcc());
		std::fill(aovNormal.begin(), aovNormal.end(), AOVAcc());
	}

	// Update running mean for first-hit albedo/normal at integer pixel (x,y)
	inline void splatAOVFirstHit(int x, int y, const Colour& albedo, const Vec3& normal)
	{
		if (x < 0 || y < 0 || x >= (int)width || y >= (int)height) return;
		const size_t i = size_t(y) * size_t(width) + size_t(x);

		// Albedo (running mean)
		{
			AOVAcc& A = aovAlbedo[i];
			A.n++;
			Colour delta = albedo - A.mean;
			A.mean = A.mean + (delta / float(A.n));
		}
		// Normal (normalize and run mean)
		{
			AOVAcc& N = aovNormal[i];
			N.n++;
			Vec3 nrm = normal;
			float len = sqrtf(nrm.x * nrm.x + nrm.y * nrm.y + nrm.z * nrm.z);
			if (len > 0.f) nrm = nrm / len;
			Colour c(nrm.x, nrm.y, nrm.z);
			Colour delta = c - N.mean;
			N.mean = N.mean + (delta / float(N.n));
		}
	}

	

};
#pragma once

#include "Core.h"
#include "Sampling.h"

class Ray
{
public:
	Vec3 o;
	Vec3 dir;
	Vec3 invDir;
	Ray()
	{
	}
	Ray(Vec3 _o, Vec3 _d)
	{
		init(_o, _d);
	}
	void init(Vec3 _o, Vec3 _d)
	{
		o = _o;
		dir = _d;
		invDir = Vec3(1.0f / dir.x, 1.0f / dir.y, 1.0f / dir.z);
	}
	Vec3 at(const float t) const
	{
		return (o + (dir * t));
	}
};

class Plane
{
public:
	Vec3 n;
	float d;
	void init(Vec3& _n, float _d)
	{
		n = _n;
		d = _d;
	}
	// Add code here
	bool rayIntersect(Ray& r, float& t)
	{
		double _t = -(Dot(n, r.o) + d) / (Dot(n, r.dir));
		if (_t >= 0) {
			return true;
		}
		return false;
	}
};

#define EPSILON 0.001f

class Triangle
{
public:
	Vertex vertices[3];
	Vec3 e1; // Edge 1
	Vec3 e2; // Edge 2
	Vec3 n; // Geometric Normal
	float area; // Triangle area
	float d; // For ray triangle if needed
	unsigned int materialIndex;
	void init(Vertex v0, Vertex v1, Vertex v2, unsigned int _materialIndex)
	{
		materialIndex = _materialIndex;
		vertices[0] = v0;
		vertices[1] = v1;
		vertices[2] = v2;
		e1 = vertices[2].p - vertices[1].p;
		e2 = vertices[0].p - vertices[2].p;
		n = e1.cross(e2).normalize();
		area = e1.cross(e2).length() * 0.5f;
		d = Dot(n, vertices[0].p);
	}
	Vec3 centre() const
	{
		return (vertices[0].p + vertices[1].p + vertices[2].p) / 3.0f;
	}
	// Add code here
	bool rayIntersect(const Ray& r, float& t, float& u, float& v) const
	{
		float denom = Dot(n, r.dir);
		if (denom == 0) { return false; }
		t = (d - Dot(n, r.o)) / denom;
		if (t < 0) { return false; }
		Vec3 p = r.at(t);
		float invArea = 1.0f / Dot(e1.cross(e2), n);
		u = Dot(e1.cross(p - vertices[1].p), n) * invArea;
		if (u < 0 || u > 1.0f) { return false; }
		v = Dot(e2.cross(p - vertices[2].p), n) * invArea;
		if (v < 0 || (u + v) > 1.0f) { return false; }
		return true;
	}
	void interpolateAttributes(const float alpha, const float beta, const float gamma, Vec3& interpolatedNormal, float& interpolatedU, float& interpolatedV) const
	{
		interpolatedNormal = vertices[0].normal * alpha + vertices[1].normal * beta + vertices[2].normal * gamma;
		interpolatedNormal = interpolatedNormal.normalize();
		interpolatedU = vertices[0].u * alpha + vertices[1].u * beta + vertices[2].u * gamma;
		interpolatedV = vertices[0].v * alpha + vertices[1].v * beta + vertices[2].v * gamma;
	}
	// Add code here
	Vec3 sample(Sampler* sampler, float& pdf)
	{
		float r1 = sampler->next();
		float r2 = sampler->next();

		pdf = 1.0f / area;

		float a = 1 - sqrtf(r1);
		float b = r2 * sqrtf(r1);
		float c = 1.0f - a - b;

		Vec3 p = vertices[0].p * a + vertices[1].p * b + vertices[2].p * c;
		return p;
	}
	Vec3 gNormal()
	{
		return (n * (Dot(vertices[0].normal, n) > 0 ? 1.0f : -1.0f));
	}
};

class AABB
{
public:
	Vec3 max;
	Vec3 min;
	AABB()
	{
		reset();
	}
	void reset()
	{
		max = Vec3(-FLT_MAX, -FLT_MAX, -FLT_MAX);
		min = Vec3(FLT_MAX, FLT_MAX, FLT_MAX);
	}
	void extend(const Vec3 p)
	{
		max = Max(max, p);
		min = Min(min, p);
	}
	// Add code here
	bool rayAABB(const Ray& r, float& t)
	{
		float tx1 = (min.x - r.o.x) * r.invDir.x;
		float tx2 = (max.x - r.o.x) * r.invDir.x;
		float tminx = std::min(tx1, tx2);
		float tmaxx = std::max(tx1, tx2);

		float ty1 = (min.y - r.o.y) * r.invDir.y;
		float ty2 = (max.y - r.o.y) * r.invDir.y;
		float tminy = std::min(ty1, ty2);
		float tmaxy = std::max(ty1, ty2);

		if ((tminx > tmaxy) || (tminy > tmaxx)) return false;

		float tz1 = (min.z - r.o.z) * r.invDir.z;
		float tz2 = (max.z - r.o.z) * r.invDir.z;
		float tminz = std::min(tz1, tz2);
		float tmaxz = std::max(tz1, tz2);

		float tminFinal = std::max(tminx, std::max(tminy, tminz));
		float tmaxFinal = std::min(tmaxx, std::min(tmaxy, tmaxz));

		t = tminFinal;
		return (tmaxFinal >= t && tmaxFinal >= 0);
	}
	// Add code here
	bool rayAABB(const Ray& r)
	{
		float t;
		return rayAABB(r, t);
	}
	// Add code here
	float area()
	{
		Vec3 size = max - min;
		return 2.0f * (size.x * size.y + size.y * size.z + size.x * size.z);
	}
};

class Sphere
{
public:
	Vec3 centre;
	float radius;
	void init(Vec3& _centre, float _radius)
	{
		centre = _centre;
		radius = _radius;
	}
	// Add code here
	bool rayIntersect(Ray& r, float& t)
	{
		Vec3 oc = r.o - centre;
		float a = Dot(r.dir, r.dir);
		float b = 2.0f * Dot(oc, r.dir);
		float c = Dot(oc, oc) - radius * radius;

		float discriminant = b * b - 4 * a * c;

		if (discriminant < 0) {
			return false; 
		}

		float sqrtDisc = sqrtf(discriminant);
	
		float t0 = (-b - sqrtDisc) / (2.0f * a);
		float t1 = (-b + sqrtDisc) / (2.0f * a);

		if (t0 > t1) std::swap(t0, t1);

		if (t0 < 0) {
			t0 = t1; 
			if (t0 < 0) return false;
		}
		t = t0;
		return true;
	}
};

struct IntersectionData
{
	unsigned int ID;
	float t;
	float alpha;
	float beta;
	float gamma;
};

#define MAXNODE_TRIANGLES 32
#define TRAVERSE_COST 1.0f
#define TRIANGLE_COST 2.0f

class BVHNode
{
public:
	AABB bounds;
	BVHNode* left = nullptr;
	BVHNode* right = nullptr;
	
	// For leaf nodes
	int startIndex = -1;
	int count = 0;
	
	BVHNode() {}
	
	~BVHNode() {
		delete left;
		delete right;
	}
	
	void build(std::vector<Triangle>& input, std::vector<Triangle>& output) {
		// Handle empty input
		if (input.empty()) {
			return;
		}
		
		// Compute bounds for all triangles
		bounds.reset();
		for (const Triangle& tri : input) {
			bounds.extend(tri.vertices[0].p);
			bounds.extend(tri.vertices[1].p);
			bounds.extend(tri.vertices[2].p);
		}
		
		// Create leaf node if we have few triangles
		if (input.size() <= MAXNODE_TRIANGLES) {
			startIndex = output.size();
			count = input.size();
			output.insert(output.end(), input.begin(), input.end());
			return;
		}
		
		// Find the axis with the largest extent
		Vec3 extent = bounds.max - bounds.min;
		int axis = 0;
		if (extent.y > extent.x) axis = 1;
		if (extent.z > extent.coords[axis]) axis = 2;
		
		// Sort triangles along the chosen axis
		std::sort(input.begin(), input.end(), [axis](const Triangle& a, const Triangle& b) {
			float ca = (a.vertices[0].p.coords[axis] + a.vertices[1].p.coords[axis] + a.vertices[2].p.coords[axis]) / 3.0f;
			float cb = (b.vertices[0].p.coords[axis] + b.vertices[1].p.coords[axis] + b.vertices[2].p.coords[axis]) / 3.0f;
			return ca < cb;
		});
		
		// Split at the median
		size_t mid = input.size() / 2;
		
		// Create child nodes
		left = new BVHNode();
		right = new BVHNode();
		
		// Split triangles between children
		std::vector<Triangle> leftTriangles(input.begin(), input.begin() + mid);
		std::vector<Triangle> rightTriangles(input.begin() + mid, input.end());
		
		// Build children recursively
		left->build(leftTriangles, output);
		right->build(rightTriangles, output);
	}
	
	IntersectionData traverse(const Ray& ray, const std::vector<Triangle>& triangles) {
		IntersectionData intersection;
		intersection.t = FLT_MAX;
		traverse(ray, triangles, intersection);
		return intersection;
	}
	
	void traverse(const Ray& ray, const std::vector<Triangle>& triangles, IntersectionData& intersection) {
		// Quick AABB test
		float tAABB;
		if (!bounds.rayAABB(ray, tAABB) || tAABB > intersection.t) {
			return;
		}
		
		// Leaf node: test all triangles
		if (!left && !right) {
			for (int i = 0; i < count; ++i) {
				const Triangle& tri = triangles[startIndex + i];
				float t, u, v;
				if (tri.rayIntersect(ray, t, u, v) && t < intersection.t) {
					intersection.t = t;
					intersection.alpha = u;
					intersection.beta = v;
					intersection.gamma = 1.0f - u - v;
					intersection.ID = startIndex + i;
				}
			}
			return;
		}
		
		// Determine which child to traverse first (closer to ray origin)
		BVHNode* first = left;
		BVHNode* second = right;
		
		if (ray.dir.dot(right->bounds.min - left->bounds.min) < 0) {
			std::swap(first, second);
		}
		
		// Traverse children
		if (first) first->traverse(ray, triangles, intersection);
		if (second && intersection.t > tAABB) second->traverse(ray, triangles, intersection);
	}
	
	bool traverseVisible(const Ray& ray, const std::vector<Triangle>& triangles, const float maxT) {
		// Quick AABB test
		float tAABB;
		if (!bounds.rayAABB(ray, tAABB) || tAABB > maxT) {
			return true; // No intersection with AABB or beyond maxT
		}
		
		// Leaf node: test all triangles
		if (!left && !right) {
			for (int i = 0; i < count; ++i) {
				const Triangle& tri = triangles[startIndex + i];
				float t, u, v;
				if (tri.rayIntersect(ray, t, u, v) && t < maxT) {
					return false; // Found an intersection before maxT
				}
			}
			return true; // No intersection found
		}
		
		// Traverse children
		if (left && !left->traverseVisible(ray, triangles, maxT)) return false;
		if (right && !right->traverseVisible(ray, triangles, maxT)) return false;
		
		return true; // No intersection found in either child
	}
};

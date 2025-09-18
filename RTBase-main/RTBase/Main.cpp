#include "GEMLoader.h"
#include "Renderer.h"
#include "SceneLoader.h"
#define NOMINMAX
#include "GamesEngineeringBase.h"
#include <unordered_map>

void runTests()
{
	// Add test code here
}

int main(int argc, char *argv[])
{
	// Add call to tests if required	
	// runTests()
	
	// Initialize default parameters
	std::string sceneName = "cornell-box";
	//std::string sceneName = "MaterialsScene";
	//std::string sceneName = "MoreScenes/materialball";
	//std::string sceneName = "MoreScenes/kitchen";
	//std::string sceneName = "MoreScenes/coffee";
	
	std::string filename = "GI.hdr";
	unsigned int MAX_SPP = 8192;
	int  renderMethod = 2	;  //1 for pathtracing, 2 for instantRadiosity, 3 for lighttracing
	
	std::cout << "Loading " << sceneName << std::endl;
	if (argc > 0)
	{
		std::unordered_map<std::string, std::string> args;
		for (int i = 1; i < argc; ++i)
		{
			std::string arg = argv[i];
			if (!arg.empty() && arg[0] == '-')
			{
				std::string argName = arg;
				if (i + 1 < argc)
				{
					std::string argValue = argv[++i];
					args[argName] = argValue;
				} else
				{
					std::cerr << "Error: Missing value for argument '" << arg << "'\n";
				}
			} else
			{
				std::cerr << "Warning: Ignoring unexpected argument '" << arg << "'\n";
			}
		}
		
	}
	Scene* scene = loadScene(sceneName);
	std::cout << "Scene Loaded " << std::endl;
	GamesEngineeringBase::Window canvas;
	
	canvas.create((unsigned int)scene->camera.width, (unsigned int)scene->camera.height, "Tracer", 1.0f);
	RayTracer rt;
	rt.init(scene, &canvas);
	bool running = true;
	GamesEngineeringBase::Timer timer;

	

	while (running)
	{
		canvas.checkInput();
		canvas.clear();
		if (canvas.keyPressed(VK_ESCAPE))
		{
			break;
		}
		if (canvas.keyPressed('W'))
		{
			viewcamera.forward();
			rt.clear();
		}
		if (canvas.keyPressed('S'))
		{
			viewcamera.back();
			rt.clear();
		}
		if (canvas.keyPressed('A'))
		{
			viewcamera.left();
			rt.clear();
		}
		if (canvas.keyPressed('D'))
		{
			viewcamera.right();
			rt.clear();
		}
		if (canvas.keyPressed('E'))
		{
			viewcamera.flyUp();
			rt.clear();
		}
		if (canvas.keyPressed('Q'))
		{
			viewcamera.flyDown();
			rt.clear();
		}
		
		if (canvas.keyPressed('M'))
		{
			
		}
		// Time how long a render call takes
		timer.reset();
		rt.render(renderMethod);
		float t = timer.dt();
		// Write
		std::cout << "SPP: " << rt.getSPP() << ", Time: " << t << "s" << std::endl;
		if (canvas.keyPressed('P'))
		{
			rt.saveHDR(filename);
		}
		if (canvas.keyPressed('L'))
		{
			size_t pos = filename.find_last_of('.');
			std::string ldrFilename = filename.substr(0, pos) + ".png";
			rt.savePNG(ldrFilename);
		}
		if (rt.getSPP() >= MAX_SPP)
		{
			rt.saveHDR(filename);
			break;
		}
		canvas.present();
	}
	return 0;
}
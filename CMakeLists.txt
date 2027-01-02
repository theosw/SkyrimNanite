cmake_minimum_required(VERSION 3.24)

project(
    SkyrimNanite
    VERSION 0.5.1
    LANGUAGES C CXX
)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set_property(GLOBAL PROPERTY USE_FOLDERS ON)

option(SNAN_BUILD_STAGE0 "Build Stage 0 NIF-to-DAG compiler and tools" ON)
option(SNAN_BUILD_STAGE1 "Build Stage 1 standalone D3D11 Nanite viewer" ON)
option(SNAN_BUILD_WORLD "Build Stage 2a ESM/BSA world scanner" ON)
option(SNAN_BUILD_PIPELINE "Build Stage 2c Tamriel cooker & distant texture atlas" ON)
option(SNAN_BUILD_PLUGIN "Build Stage 2b SkyrimNanite SKSE plugin DLL (Steam and GOG)" ON)
option(SNAN_VR "Also support Skyrim VR 1.4.15 in the SKSE plugin (experimental)" OFF)
option(SNAN_BUILD_TESTS "Build Catch2 unit and GPU tests" ON)
option(SNAN_HARDWARE_TESTS "Build and register standalone hardware D3D11 tests (includes debug devices)" OFF)

if(WIN32)
    enable_language(RC)
endif()

function(snan_add_version_info target description original_filename file_type)
    if(WIN32)
        set(SNAN_RC_DESCRIPTION "${description}")
        set(SNAN_RC_INTERNAL_NAME "${target}")
        set(SNAN_RC_ORIGINAL_FILENAME "${original_filename}")
        set(SNAN_RC_FILETYPE "${file_type}")
        set(_rc_out "${CMAKE_CURRENT_BINARY_DIR}/version_info/${target}.rc")
        configure_file("${CMAKE_CURRENT_SOURCE_DIR}/cmake/VersionInfo.rc.in" "${_rc_out}" @ONLY)
        target_sources(${target} PRIVATE "${_rc_out}")
    endif()
    if(MSVC)
        # Release PE hygiene: valid header CheckSum (/RELEASE), dead-code folding, ASLR/DEP.
        target_link_options(${target} PRIVATE
            $<$<CONFIG:Release>:/RELEASE>
            $<$<CONFIG:Release>:/OPT:REF>
            $<$<CONFIG:Release>:/OPT:ICF>
            /DYNAMICBASE
            /HIGHENTROPYVA
            /NXCOMPAT
        )
        # Enable Control Flow Guard on standalone executables only (skip injected SKSE DLL for
        # host/SKSE/Detours trampolines). Do NOT enable /CETCOMPAT: MO2 USVFS injects into
        # SkyrimNaniteBuilder.exe and snan_cook_world.exe via SetThreadContext/ret stubs that
        # Intel CET hardware shadow stacks reject.
        if(NOT "${file_type}" STREQUAL "VFT_DLL")
            target_compile_options(${target} PRIVATE $<$<CONFIG:Release>:/guard:cf>)
            target_link_options(${target} PRIVATE $<$<CONFIG:Release>:/guard:cf> /CETCOMPAT:NO)
        endif()
    endif()
endfunction()

if(MSVC)
    # Source names in messages stay short, and a download does not name the folders of the PC it was built on.
    foreach(folder "${CMAKE_CURRENT_SOURCE_DIR}" "$ENV{TRP_DEPENDENCY_ROOT}")
        if(folder)
            file(TO_NATIVE_PATH "${folder}/" folder)
            add_compile_options("/d1trimfile:${folder}")
        endif()
    endforeach()
endif()

find_package(spdlog CONFIG REQUIRED)

# ---------------------------------------------------------------------------
# Shared binary & GPU data format library (zero heavy deps)
# ---------------------------------------------------------------------------
add_library(SkyrimNaniteFormat STATIC
    src/core/ClusterBitstreamCodec.h
    src/core/ClusterBitstreamCodec.cpp
    src/core/Quantization.h
    src/core/SgrsFormat.h
    src/core/SgrsFormat.cpp
    src/core/ShadowBatchFormat.h
    src/core/SnanFormat.h
    src/core/SnanFormat.cpp
    src/core/SnanV2Format.h
    src/core/SnanV2Format.cpp
)

target_include_directories(SkyrimNaniteFormat
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_compile_definitions(SkyrimNaniteFormat
    PUBLIC
        UNICODE
        _UNICODE
        WIN32_LEAN_AND_MEAN
        NOMINMAX
)

if(MSVC)
    target_compile_options(SkyrimNaniteFormat PRIVATE /MP /W4 /permissive- /Zc:__cplusplus /utf-8 /FS)
endif()

# ---------------------------------------------------------------------------
# Stage 0: meshoptimizer + nifly + DAG Builder + snan_cook CLI
# ---------------------------------------------------------------------------
if(SNAN_BUILD_STAGE0 OR SNAN_BUILD_PIPELINE OR SNAN_BUILD_PLUGIN)
    set(MESHOPT_BUILD_DEMO OFF CACHE BOOL "" FORCE)
    set(MESHOPT_BUILD_GLTFPACK OFF CACHE BOOL "" FORCE)
    set(MESHOPT_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(MESHOPT_INSTALL OFF CACHE BOOL "" FORCE)
    add_subdirectory(third_party/meshoptimizer EXCLUDE_FROM_ALL)

    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
    add_subdirectory(third_party/nifly EXCLUDE_FROM_ALL)
    if(MSVC)
        target_compile_options(nifly PRIVATE /W0 /FS)
        target_compile_options(meshoptimizer PRIVATE /W0 /FS)
    endif()

    add_library(SkyrimNaniteCore STATIC
        src/core/DagBuilder.h
        src/core/DagBuilder.cpp
        src/core/StaticMeshCut.h
        src/core/StaticMeshCut.cpp
        src/core/NifLoader.h
        src/core/NifLoader.cpp
    )

    target_include_directories(SkyrimNaniteCore
        PUBLIC
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/meshoptimizer/demo"
    )

    target_link_libraries(SkyrimNaniteCore
        PUBLIC
            SkyrimNaniteFormat
            meshoptimizer
            nifly
            spdlog::spdlog
    )

    if(MSVC)
        target_compile_options(SkyrimNaniteCore PRIVATE /MP /W4 /permissive- /Zc:__cplusplus /utf-8 /FS)
    endif()

    if(SNAN_BUILD_STAGE0)
        add_executable(snan_cook
            src/tools/snan_cook/main.cpp
        )
        target_link_libraries(snan_cook PRIVATE SkyrimNaniteCore)
        if(MSVC)
            target_compile_options(snan_cook PRIVATE /MP /W4 /permissive- /Zc:__cplusplus /utf-8 /FS)
        endif()

        add_executable(snan_repack_v2
            src/tools/snan_repack_v2/main.cpp
        )
        target_link_libraries(snan_repack_v2 PRIVATE SkyrimNaniteFormat)
        if(MSVC)
            target_compile_options(snan_repack_v2 PRIVATE /MP /W4 /permissive- /Zc:__cplusplus /utf-8 /FS)
        endif()
    endif()
endif()

# ---------------------------------------------------------------------------
# Stage 2a: Multi-plugin ESM/ESP/ESL Scanner + BSA v104/v105 Extractor
# ---------------------------------------------------------------------------
if(SNAN_BUILD_WORLD OR SNAN_BUILD_PIPELINE OR SNAN_BUILD_STAGE1 OR SNAN_BUILD_PLUGIN)
    set(SNAN_LZ4_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/lz4/lib")
    set(SNAN_MINIZ_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/miniz")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/miniz_export.h" "#pragma once\n#define MINIZ_EXPORT\n")

    add_library(SkyrimNaniteWorldCodecs STATIC
        "${SNAN_LZ4_DIR}/lz4.c"
        "${SNAN_LZ4_DIR}/lz4frame.c"
        "${SNAN_LZ4_DIR}/lz4hc.c"
        "${SNAN_LZ4_DIR}/xxhash.c"
        "${SNAN_MINIZ_DIR}/miniz.c"
        "${SNAN_MINIZ_DIR}/miniz_tinfl.c"
        "${SNAN_MINIZ_DIR}/miniz_tdef.c"
        "${SNAN_MINIZ_DIR}/miniz_zip.c"
    )
    target_include_directories(SkyrimNaniteWorldCodecs SYSTEM PUBLIC
        "${SNAN_LZ4_DIR}"
        "${SNAN_MINIZ_DIR}"
        "${CMAKE_CURRENT_BINARY_DIR}"
    )
    target_compile_definitions(SkyrimNaniteWorldCodecs PUBLIC MINIZ_NO_ZLIB_COMPATIBLE_NAMES)
    if(MSVC)
        target_compile_options(SkyrimNaniteWorldCodecs PRIVATE /W0 /MP /FS)
    endif()

    add_library(SkyrimNaniteWorldLib STATIC
        src/world/BaseSwaps.cpp
        src/world/BaseSwaps.h
        src/world/SeasonSwaps.cpp
        src/world/SeasonSwaps.h
        src/world/Mo2Profile.cpp
        src/world/Mo2Profile.h
        src/world/BsaReader.h
        src/world/BsaReader.cpp
        src/world/StockObjectLod.h
        src/world/StockObjectLod.cpp
        src/world/CgidGrassLoader.h
        src/world/CgidGrassLoader.cpp
        src/world/AnimationCatalog.h
        src/world/AnimationCatalog.cpp
        src/world/EmittanceCatalog.h
        src/world/EmittanceCatalog.cpp
        src/world/FxCatalog.h
        src/world/FxCatalog.cpp
        src/world/EnableParents.h
        src/world/EnableParents.cpp
        src/world/EsmWorldScanner.h
        src/world/EsmWorldScanner.cpp
        src/world/TerrainShadow.h
        src/world/TerrainShadow.cpp
        src/world/LandSurface.cpp
        src/world/VirtualTerrain.cpp
        src/world/VirtualTerrain.h
        src/world/WorldCacheFormat.h
        src/world/WorldCacheFormat.cpp
    )
    target_include_directories(SkyrimNaniteWorldLib
        PUBLIC
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/world"
    )
    target_link_libraries(SkyrimNaniteWorldLib PRIVATE SkyrimNaniteWorldCodecs)
    if(MSVC)
        target_compile_options(SkyrimNaniteWorldLib PRIVATE /MP /W4 /permissive- /Zc:__cplusplus /utf-8 /FS)
    endif()

    if(SNAN_BUILD_WORLD)
        add_executable(snan_scan_world src/world/snan_scan_world.cpp)
        target_link_libraries(snan_scan_world PRIVATE SkyrimNaniteWorldLib)
        if(MSVC)
            target_compile_options(snan_scan_world PRIVATE /MP /W4 /permissive- /Zc:__cplusplus /utf-8 /FS)
        endif()
    endif()
endif()

# ---------------------------------------------------------------------------
# Stage 2c: Full World Cooker & GPU Distant Texture2DArray Atlas
# ---------------------------------------------------------------------------
if(SNAN_BUILD_PIPELINE OR SNAN_BUILD_STAGE1 OR SNAN_BUILD_PLUGIN)
    find_package(directxtk CONFIG REQUIRED)
    find_package(directxmath CONFIG REQUIRED)

    add_library(SkyrimNanitePipelineLib STATIC
        src/pipeline/WorldCooker.h
        src/pipeline/WorldCooker.cpp
        src/pipeline/WorldFxExtractor.h
        src/pipeline/WorldFxExtractor.cpp
        src/pipeline/ProfileSources.cpp
        src/pipeline/ProfileSources.h
        src/pipeline/LandscapeMaterials.h
        src/pipeline/LandscapeMaterials.cpp
        src/pipeline/MountainCasters.h
        src/pipeline/CityHouse.h
        src/pipeline/CityHouse.cpp
        src/pipeline/QuestTrees.h
        src/pipeline/QuestTrees.cpp
        src/pipeline/DistantTextureAtlas.h
        src/pipeline/DistantTextureAtlas.cpp
        src/pipeline/VirtualTerrainMaterials.h
        src/pipeline/VirtualTerrainMaterials.cpp
        src/pipeline/GrassCacheBuilder.h
        src/pipeline/GrassCacheBuilder.cpp
        src/pipeline/GroundNoise.cpp
        src/pipeline/GrassLod.h
        src/pipeline/GrassLod.cpp
        src/pipeline/GrassLodBaker.cpp
        src/autocook/AutoCook.h
        src/autocook/AutoCook.cpp
        src/autocook/Bake.h
        src/autocook/Bake.cpp
    )
    find_path(SNAN_SIMPLEINI_INCLUDE_DIR SimpleIni.h REQUIRED)
    target_include_directories(SkyrimNanitePipelineLib
        PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )
    target_include_directories(SkyrimNanitePipelineLib SYSTEM PRIVATE "${SNAN_SIMPLEINI_INCLUDE_DIR}")
    target_link_libraries(SkyrimNanitePipelineLib
        PUBLIC
            SkyrimNaniteCore
            SkyrimNaniteWorldLib
            d3d11
            dxgi
            d3dcompiler
        PRIVATE
            SkyrimNaniteWorldCodecs
            Microsoft::DirectXMath
            Microsoft::DirectXTK
            spdlog::spdlog
    )
    if(MSVC)
        target_compile_options(SkyrimNanitePipelineLib PRIVATE /MP /W4 /permissive- /Zc:__cplusplus /utf-8 /FS)
    endif()

    if(SNAN_BUILD_PIPELINE)
        # Names from any language survive in arguments and paths.
        set(SNAN_UTF8_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/src/tools/utf8.manifest")
        add_executable(SkyrimNaniteBuilder WIN32 src/autocook/Builder.cpp src/autocook/Builder.manifest)
        snan_add_version_info(SkyrimNaniteBuilder "SkyrimNanite Distant Geometry Cache Builder" "SkyrimNaniteBuilder.exe" "VFT_APP")
        target_include_directories(SkyrimNaniteBuilder SYSTEM PRIVATE "${SNAN_SIMPLEINI_INCLUDE_DIR}")
        target_link_libraries(SkyrimNaniteBuilder PRIVATE SkyrimNanitePipelineLib comctl32)
        if(MSVC)
            target_compile_options(SkyrimNaniteBuilder PRIVATE /W4 /permissive- /Zc:__cplusplus /utf-8 /FS)
        endif()
        add_executable(snan_grass_lod src/pipeline/snan_grass_lod.cpp ${SNAN_UTF8_MANIFEST})
        snan_add_version_info(snan_grass_lod "SkyrimNanite Distant Grass LOD Cooker" "snan_grass_lod.exe" "VFT_APP")
        target_link_libraries(snan_grass_lod PRIVATE SkyrimNanitePipelineLib)
        add_executable(snan_add_season src/pipeline/snan_add_season.cpp ${SNAN_UTF8_MANIFEST})
        snan_add_version_info(snan_add_season "SkyrimNanite Seasonal Cache Updater" "snan_add_season.exe" "VFT_APP")
        target_link_libraries(snan_add_season PRIVATE SkyrimNanitePipelineLib)
        add_executable(snan_cook_world src/pipeline/snan_cook_world.cpp ${SNAN_UTF8_MANIFEST})
        snan_add_version_info(snan_cook_world "SkyrimNanite Worldspace Cooker" "snan_cook_world.exe" "VFT_APP")
        target_link_libraries(snan_cook_world PRIVATE SkyrimNanitePipelineLib)
        if(MSVC)
            target_compile_options(snan_cook_world PRIVATE /MP /W4 /permissive- /Zc:__cplusplus /utf-8 /FS)
        endif()
    endif()
endif()

# ---------------------------------------------------------------------------
# Stage 1: Standalone D3D11 GPU-Driven Nanite Renderer + Interactive Viewer
# ---------------------------------------------------------------------------
if(SNAN_BUILD_STAGE1 OR SNAN_BUILD_PLUGIN)

    add_library(SkyrimNaniteViewerLib STATIC
        src/viewer/D3D11NaniteRenderer.h
        src/viewer/D3D11NaniteRenderer.cpp
        src/viewer/PersistentRefCandidate.h
        src/viewer/PhotoTextures.h
        src/viewer/PhotoTextures.cpp
        src/viewer/CompactPoolAllocator.h
        src/viewer/MaterialStreamCache.h
        src/viewer/MaterialStreamCache.cpp
        src/viewer/TerrainLighting.h
        src/viewer/TerrainLighting.cpp
        src/viewer/LandPass.cpp
        src/viewer/VirtualTerrainPass.cpp
        src/viewer/VirtualTerrainPass.h
        src/viewer/DistantSun.cpp
        src/viewer/CellTransition.cpp
        src/viewer/NativeLighting.h
        src/viewer/NativeLighting.cpp
        src/viewer/ReplayFrame.h
        src/viewer/ReplayFrame.cpp
        src/viewer/SceneBuilder.h
        src/viewer/SceneBuilder.cpp
        src/viewer/ShadowCascadeBatcher.h
        src/viewer/ShadowCascadeBatcher.cpp
    )

    target_include_directories(SkyrimNaniteViewerLib
        PUBLIC
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )

    target_compile_definitions(SkyrimNaniteViewerLib
        PUBLIC
            SNAN_SHADER_DIR=L"${CMAKE_CURRENT_SOURCE_DIR}/src/viewer/Shaders"
    )

    target_link_libraries(SkyrimNaniteViewerLib
        PUBLIC
            SkyrimNaniteFormat
            SkyrimNaniteWorldLib
            SkyrimNanitePipelineLib
            Microsoft::DirectXMath
            spdlog::spdlog
            d3d11
            dxgi
            d3dcompiler
            dxguid
        PRIVATE
            Microsoft::DirectXTK
    )

    if(MSVC)
        target_compile_options(SkyrimNaniteViewerLib PRIVATE /MP /W4 /permissive- /Zc:__cplusplus /utf-8 /FS)
    endif()

    if(SNAN_BUILD_STAGE1)
        add_executable(snan_replay src/tools/snan_replay.cpp)
        target_link_libraries(snan_replay PRIVATE SkyrimNaniteViewerLib SkyrimNaniteWorldCodecs)
        if(MSVC)
            target_compile_options(snan_replay PRIVATE /MP /W4 /permissive- /Zc:__cplusplus /utf-8 /FS)
        endif()
        option(SNAN_BUILD_FOLIAGE_BENCH "Build opt-in read-only LoreRim foliage WARP benchmark" OFF)
        if(SNAN_BUILD_FOLIAGE_BENCH)
            add_executable(snan_foliage_bench src/tools/snan_foliage_bench.cpp)
            target_link_libraries(snan_foliage_bench PRIVATE SkyrimNaniteViewerLib SkyrimNaniteWorldCodecs Microsoft::DirectXTK)
            if(MSVC)
                target_compile_options(snan_foliage_bench PRIVATE /MP /W4 /permissive- /Zc:__cplusplus /utf-8 /FS)
            endif()
        endif()
        find_package(imgui CONFIG REQUIRED)
        add_executable(SkyrimNaniteViewer
            src/viewer/main.cpp
        )
        target_link_libraries(SkyrimNaniteViewer
            PRIVATE
                SkyrimNaniteViewerLib
                SkyrimNaniteWorldCodecs
                imgui::imgui
        )
        if(MSVC)
            target_compile_options(SkyrimNaniteViewer PRIVATE /MP /W4 /permissive- /Zc:__cplusplus /utf-8 /FS)
        endif()
    endif()
endif()

# ---------------------------------------------------------------------------
# Stage 2b: SkyrimNanite SKSE Plugin DLL (see RuntimeProfiles.h for exact versions)
# ---------------------------------------------------------------------------
if(SNAN_BUILD_PLUGIN)
    set(ENABLE_SKYRIM_SE ON CACHE BOOL "" FORCE)
    set(ENABLE_SKYRIM_AE ON CACHE BOOL "" FORCE)
    set(ENABLE_SKYRIM_VR ${SNAN_VR} CACHE BOOL "" FORCE)
    set(SKSE_SUPPORT_XBYAK OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTS OFF CACHE BOOL "" FORCE)

    find_path(SNAN_SIMPLEINI_INCLUDE_DIR SimpleIni.h REQUIRED)
    include(src/skse/Detours.cmake)
    find_package(imgui CONFIG REQUIRED)

    set(SNAN_COMMONLIBSSE_NG_DIR
        "$ENV{TRP_DEPENDENCY_ROOT}/CommonLibSSE-NG"
        CACHE PATH
        "Path to CommonLibSSE-NG checkout"
    )
    add_compile_definitions(SKYRIM)
    add_subdirectory("${SNAN_COMMONLIBSSE_NG_DIR}" CommonLibSSE EXCLUDE_FROM_ALL)
    if(MSVC)
        target_compile_options(CommonLibSSE PRIVATE /FS)
    endif()

    add_library(SkyrimNaniteRuntime STATIC
        src/skse/Config.h
        src/skse/Config.cpp
        src/skse/PhotoControls.cpp
        src/skse/EnbExterior.h
        src/skse/ActiveCellMask.h
        src/skse/GrassHandoff.h
        src/skse/ActiveCellMask.cpp
        src/skse/ActiveCellPair.cpp
        src/skse/ActiveIndexCache.cpp
        src/skse/ActiveCellCoverage.cpp
        src/skse/ActiveTrial.cpp
        src/skse/D3D11StateGuard.h
        src/skse/D3D11StateGuard.cpp
    )
    target_include_directories(SkyrimNaniteRuntime
        PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src/skse"
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src"
        SYSTEM PRIVATE "${SNAN_SIMPLEINI_INCLUDE_DIR}"
    )
    target_link_libraries(SkyrimNaniteRuntime PUBLIC d3d11 dxgi PRIVATE SkyrimNaniteCore)
    target_compile_definitions(SkyrimNaniteRuntime PUBLIC UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN)

    add_library(SkyrimNanite SHARED
        src/skse/Plugin.cpp
        src/skse/RuntimeProfiles.h
        src/skse/SessionDiagnostics.cpp
        src/skse/PhotoMenu.cpp
        src/skse/PhotoCapture.cpp
        src/skse/PhotoSourceSession.cpp
        src/skse/Startup.h
        src/skse/Startup.cpp
        src/skse/SettingsPanel.h
        src/skse/SettingsPanel.cpp
        src/skse/SettingsPanelInput.cpp
        src/skse/SettingsPanelInput.h
        src/skse/GroundNoiseSwap.h
        src/skse/GroundNoiseSwap.cpp
        src/skse/OnVisibleHook.h
        src/skse/TerrainHandoff.h
        src/skse/TerrainHandoff.cpp
        src/skse/ActiveStaticShadowRegistry.h
        src/skse/ActiveStaticShadowRegistry.cpp
        src/skse/ActiveCellCensus.cpp
        src/skse/ActiveCellWhitelist.cpp
        src/skse/ActiveCellWhitelistCensus.cpp
        src/skse/ActiveCellProbe.cpp
        src/skse/ActiveCellExperiment.cpp
        src/skse/SkyrimHookLayer.cpp
        src/skse/NaniteRuntimeBackend.h
        src/skse/NaniteRuntimeBackend.cpp
    )
    snan_add_version_info(SkyrimNanite "SkyrimNanite SKSE Plugin" "SkyrimNanite.dll" "VFT_DLL")
    target_precompile_headers(SkyrimNanite PRIVATE src/skse/PCH.h)
    target_include_directories(SkyrimNanite PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/skse")
    target_include_directories(SkyrimNanite SYSTEM PRIVATE "${SNAN_SIMPLEINI_INCLUDE_DIR}")
    target_link_libraries(SkyrimNanite
        PRIVATE
            SkyrimNaniteRuntime
            SkyrimNaniteViewerLib
            SkyrimNanitePipelineLib
            CommonLibSSE::CommonLibSSE
            SNANDetours
            imgui::imgui
            spdlog::spdlog
    )

    set(SNAN_PLUGIN_STAGE_DIR "${CMAKE_BINARY_DIR}/stage/$<CONFIG>/SKSE/Plugins")
    set_target_properties(SkyrimNanite PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SNAN_PLUGIN_STAGE_DIR}")

    add_custom_target(SkyrimNanitePluginAssets
        COMMAND ${CMAKE_COMMAND} -E make_directory "${SNAN_PLUGIN_STAGE_DIR}/SkyrimNanite/Shaders"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/package/SKSE/Plugins/SkyrimNanite.ini"
            "${SNAN_PLUGIN_STAGE_DIR}/SkyrimNanite.ini"
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_CURRENT_SOURCE_DIR}/src/viewer/Shaders"
            "${SNAN_PLUGIN_STAGE_DIR}/SkyrimNanite/Shaders"
        VERBATIM
    )
    add_dependencies(SkyrimNanite SkyrimNanitePluginAssets)
    if(SNAN_BUILD_PIPELINE)
        # The mod builds the distance itself at the first launch and brings the tools for it.
        # Grass LOD baking and season folding live inside snan_cook_world (--grass-lod / --add-season).
        set(SNAN_MOD_TOOLS SkyrimNaniteBuilder snan_cook_world)
        set(SNAN_MOD_TOOL_FILES ${SNAN_MOD_TOOLS})
        list(TRANSFORM SNAN_MOD_TOOL_FILES REPLACE "(.+)" "$<TARGET_FILE:\\1>")
        add_custom_target(SkyrimNaniteModTools ALL
            COMMAND ${CMAKE_COMMAND} -E make_directory "${SNAN_PLUGIN_STAGE_DIR}/SkyrimNanite/Tools"
            COMMAND ${CMAKE_COMMAND} -E rm -f
                "${SNAN_PLUGIN_STAGE_DIR}/SkyrimNanite/Tools/snan_grass_lod.exe"
                "${SNAN_PLUGIN_STAGE_DIR}/SkyrimNanite/Tools/snan_add_season.exe"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${SNAN_MOD_TOOL_FILES} "${SNAN_PLUGIN_STAGE_DIR}/SkyrimNanite/Tools"
            VERBATIM
        )
        add_dependencies(SkyrimNaniteModTools ${SNAN_MOD_TOOLS})
    endif()

    if(MSVC)
        target_compile_options(SkyrimNaniteRuntime PRIVATE /W4 /MP /FS /utf-8 /permissive- /Zc:__cplusplus /external:W0)
        target_compile_options(SkyrimNanite PRIVATE /W4 /MP /FS /utf-8 /permissive- /Zc:__cplusplus /external:W0)
    endif()
endif()

# ---------------------------------------------------------------------------
# Unified Test Suites
# ---------------------------------------------------------------------------
if(SNAN_BUILD_TESTS)
    enable_testing()
    find_package(Catch2 3 CONFIG REQUIRED)

    # Suites that can make D3D11 devices get software devices without the debug layer, from CTest or by hand.
    # Dozens of hardware debug devices in one run have crashed the NVIDIA driver (0x116).
    # SNAN_HARDWARE_TESTS=OFF (default) compiles out hardware-device opt-in completely.
    set(SNAN_STAGE1_WARP_SHARDS 4 CACHE STRING "Number of parallel non-perf WARP CTest shards for Stage1_D3D11NaniteGpu (1 disables sharding)")
    if(NOT SNAN_STAGE1_WARP_SHARDS MATCHES "^[1-9][0-9]*$")
        message(FATAL_ERROR "SNAN_STAGE1_WARP_SHARDS must be a positive integer, got '${SNAN_STAGE1_WARP_SHARDS}'")
    endif()
    function(snan_d3d11_tests target)
        target_sources(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/TestDevice.h" "${CMAKE_CURRENT_SOURCE_DIR}/tests/D3D11TestMain.cpp")
        target_link_libraries(${target} PRIVATE Catch2::Catch2 d3d11)
        if(SNAN_HARDWARE_TESTS)
            target_compile_definitions(${target} PRIVATE SNAN_HARDWARE_TESTS)
            set_tests_properties(${ARGN} PROPERTIES ENVIRONMENT "SNAN_TEST_D3D11_WARP=1")
        else()
            set_tests_properties(${ARGN} PROPERTIES
                ENVIRONMENT "SNAN_TEST_D3D11_WARP=1"
                ENVIRONMENT_MODIFICATION "SNAN_ADAPTER=unset:;SNAN_ATLAS_WARP=set:1;SNAN_TEST_D3D11_HW=unset:")
        endif()
    endfunction()

    if(SNAN_BUILD_STAGE0)
        add_executable(SkyrimNaniteStage0Tests tests/DagBuilderTests.cpp tests/StaticMeshCutTests.cpp tests/ClusterBitstreamTests.cpp tests/SnanV2FormatTests.cpp)
        target_link_libraries(SkyrimNaniteStage0Tests PRIVATE SkyrimNaniteCore Catch2::Catch2WithMain)
        if(MSVC)
            target_compile_options(SkyrimNaniteStage0Tests PRIVATE /MP /W4 /permissive- /Zc:__cplusplus /utf-8 /FS)
        endif()
        add_test(NAME Stage0_DagBuilder COMMAND SkyrimNaniteStage0Tests)
        # Wall-clock corpus budget (REQUIRE(totalMs < 5000)) must not compete with parallel WARP shards.
        set_tests_properties(Stage0_DagBuilder PROPERTIES RUN_SERIAL TRUE COST 1000)
    endif()

    if(SNAN_BUILD_STAGE1)
        add_executable(SkyrimNaniteStage1Tests tests/D3D11NaniteGpuTests.cpp tests/AtlasUploadTests.cpp tests/DistantSunTests.cpp tests/LandPassTests.cpp tests/VirtualTerrainTests.cpp tests/VirtualTerrainLightingTests.cpp tests/Coexistence030Tests.cpp tests/CellTransitionTests.cpp tests/PredictiveStreamingTests.cpp tests/UnifiedVisBufferTests.cpp tests/StreamedMaterialsTests.cpp tests/BvhAndCompactPoolTests.cpp tests/BitstreamGpuDecodeTests.cpp tests/CompressedVramPoolTests.cpp)
        target_link_libraries(SkyrimNaniteStage1Tests PRIVATE SkyrimNaniteViewerLib)
        target_compile_definitions(SkyrimNaniteStage1Tests PRIVATE PROJECT_ROOT=L"${CMAKE_CURRENT_SOURCE_DIR}")
        if(MSVC)
            target_compile_options(SkyrimNaniteStage1Tests PRIVATE /MP /W4 /permissive- /Zc:__cplusplus /utf-8 /FS)
        endif()
        if(SNAN_HARDWARE_TESTS OR SNAN_STAGE1_WARP_SHARDS LESS_EQUAL 1)
            add_test(NAME Stage1_D3D11NaniteGpu COMMAND SkyrimNaniteStage1Tests)
            snan_d3d11_tests(SkyrimNaniteStage1Tests Stage1_D3D11NaniteGpu)
        else()
            set(_snan_stage1_shard_tests Stage1_D3D11NaniteGpu_Perf)
            add_test(NAME Stage1_D3D11NaniteGpu_Perf
                COMMAND SkyrimNaniteStage1Tests "[perf]")
            set_tests_properties(Stage1_D3D11NaniteGpu_Perf PROPERTIES COST 100)
            math(EXPR _snan_stage1_last_shard "${SNAN_STAGE1_WARP_SHARDS} - 1")
            foreach(_snan_shard RANGE 0 ${_snan_stage1_last_shard})
                set(_snan_test_name "Stage1_D3D11NaniteGpu_Shard${_snan_shard}")
                add_test(NAME ${_snan_test_name}
                    COMMAND SkyrimNaniteStage1Tests
                        "~[perf]"
                        --order rand --rng-seed 1
                        --shard-count ${SNAN_STAGE1_WARP_SHARDS}
                        --shard-index ${_snan_shard})
                set_tests_properties(${_snan_test_name} PROPERTIES COST 50)
                list(APPEND _snan_stage1_shard_tests ${_snan_test_name})
            endforeach()
            snan_d3d11_tests(SkyrimNaniteStage1Tests ${_snan_stage1_shard_tests})
        endif()

        add_executable(SkyrimNaniteShadowTests tests/ShadowCascadeBatcherTests.cpp)
        target_link_libraries(SkyrimNaniteShadowTests PRIVATE SkyrimNaniteViewerLib)
        target_compile_definitions(SkyrimNaniteShadowTests PRIVATE
            PROJECT_ROOT=L"${CMAKE_CURRENT_SOURCE_DIR}"
            SNAN_SHADOW_SHADER_DIR=L"${CMAKE_CURRENT_SOURCE_DIR}/src/viewer/Shaders"
        )
        if(MSVC)
            target_compile_options(SkyrimNaniteShadowTests PRIVATE /MP /W4 /permissive- /Zc:__cplusplus /utf-8 /FS)
        endif()
        add_test(NAME Stage3a_ShadowCascadeBatcher COMMAND SkyrimNaniteShadowTests)
        snan_d3d11_tests(SkyrimNaniteShadowTests Stage3a_ShadowCascadeBatcher)
    endif()

    if(SNAN_BUILD_WORLD)
        add_executable(SkyrimNaniteWorldTests src/world/WorldScannerTests.cpp)
        target_link_libraries(SkyrimNaniteWorldTests PRIVATE SkyrimNaniteWorldLib SkyrimNaniteWorldCodecs Catch2::Catch2WithMain)
        if(MSVC)
            target_compile_options(SkyrimNaniteWorldTests PRIVATE /MP /W4 /permissive- /Zc:__cplusplus /utf-8 /FS)
        endif()
        add_test(NAME Stage2a_WorldSynthetic COMMAND SkyrimNaniteWorldTests "[synthetic]")
        add_test(NAME Stage2a_WorldTamriel COMMAND SkyrimNaniteWorldTests "[corpus]")
        # Wall-clock Tamriel parse budget (CHECK(s.parseMs < 3000)) runs uncontested before WARP shards.
        set_tests_properties(Stage2a_WorldTamriel PROPERTIES RUN_SERIAL TRUE COST 1000)
        add_test(NAME Stage2a_WorldCgid COMMAND SkyrimNaniteWorldTests "[cgid]")
    endif()

    if(SNAN_BUILD_PIPELINE)
        add_executable(SkyrimNanitePipelineTests src/pipeline/PipelineTests.cpp src/pipeline/GrassLodTests.cpp
            src/pipeline/MountainCasterTests.cpp
            src/pipeline/CityHouseTests.cpp
            src/autocook/AutoCookTests.cpp)
        target_link_libraries(SkyrimNanitePipelineTests PRIVATE SkyrimNanitePipelineLib SkyrimNaniteWorldCodecs nifly)
        target_compile_definitions(SkyrimNanitePipelineTests PRIVATE PROJECT_ROOT=L"${CMAKE_CURRENT_SOURCE_DIR}")
        if(MSVC)
            target_compile_options(SkyrimNanitePipelineTests PRIVATE /MP /W4 /permissive- /Zc:__cplusplus /utf-8 /FS)
        endif()
        add_test(NAME Stage2c_PipelineSynthetic COMMAND SkyrimNanitePipelineTests "[synthetic],[tree-corpus],[city-panels]")
        snan_d3d11_tests(SkyrimNanitePipelineTests Stage2c_PipelineSynthetic)
        # Warm reuse wall-clock budget (CHECK(warm.wallTimeMs < 1000)) runs uncontested before WARP shards.
        set_tests_properties(Stage2c_PipelineSynthetic PROPERTIES RUN_SERIAL TRUE COST 1000)
    endif()

    if(SNAN_BUILD_PLUGIN)
        add_executable(SkyrimNaniteSkseUnitTests
            src/skse/UnitTests.cpp
            src/skse/SettingsPanel.cpp
            tests/SettingsPanelStateTests.cpp
            tests/ActiveSourceTests.cpp
            tests/ActiveCoverageTests.cpp
            tests/ActiveTrialTests.cpp
            tests/NativeLodTileCoverageTests.cpp
            src/skse/PhotoCapture.cpp
            src/skse/PhotoSourceSession.cpp
            src/skse/PhotoCaptureTests.cpp
            src/skse/NaniteRuntimeBackendTests.cpp
            src/skse/NaniteRuntimeBackend.cpp
        )
        target_include_directories(SkyrimNaniteSkseUnitTests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/skse")
        # Exercise the real NiPointer and pointer hash without loading the game allocator.
        target_include_directories(SkyrimNaniteSkseUnitTests SYSTEM PRIVATE "${SNAN_COMMONLIBSSE_NG_DIR}/include")
        target_link_libraries(SkyrimNaniteSkseUnitTests PRIVATE SkyrimNaniteRuntime SkyrimNaniteViewerLib imgui::imgui spdlog::spdlog d3dcompiler)
        target_compile_definitions(SkyrimNaniteSkseUnitTests PRIVATE PROJECT_ROOT=L"${CMAKE_CURRENT_SOURCE_DIR}")
        if(MSVC)
            target_compile_options(SkyrimNaniteSkseUnitTests PRIVATE /MP /W4 /permissive- /Zc:__cplusplus /utf-8 /FS /external:W0)
        endif()
        add_test(NAME Stage2b_SkseUnitTests COMMAND SkyrimNaniteSkseUnitTests)
        snan_d3d11_tests(SkyrimNaniteSkseUnitTests Stage2b_SkseUnitTests)
    endif()
endif()

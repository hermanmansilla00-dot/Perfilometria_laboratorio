cmake_minimum_required(VERSION 3.10)

project(LaboratorioOptica VERSION 1.0)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# 1. Encontrar los paquetes principales del sistema
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Ceres REQUIRED)

# 2. Encontrar FreeType y asegurar el alias que VTK exige
find_package(Freetype REQUIRED)
if(NOT TARGET Freetype::Freetype)
    if(TARGET FREETYPE::FREETYPE)
        add_library(Freetype::Freetype ALIAS FREETYPE::FREETYPE)
    elseif(TARGET freetype)
        add_library(Freetype::Freetype ALIAS freetype)
    endif()
endif()

# 3. Encontrar JsonCpp y asegurar el alias que VTK exige
find_package(jsoncpp REQUIRED)
if(NOT TARGET JsonCpp::JsonCpp)
    if(TARGET jsoncpp)
        add_library(JsonCpp::JsonCpp ALIAS jsoncpp)
    endif()
endif()

# 4. Cargar VTK con los componentes básicos de renderizado
find_package(VTK COMPONENTS
        CommonCore
        CommonDataModel
        FiltersSources
        FiltersGeneral
        RenderingCore
        RenderingOpenGL2
        RenderingAnnotation # <-- AÑADIR ESTE MÓDULO CRÍTICO AQUÍ
        InteractionStyle
        RenderingUI
        REQUIRED
)

# 5. Declaración de ejecutables
add_executable(main src/main.cpp)
target_link_libraries(main
        PRIVATE
        ${OpenCV_LIBS}
        ${VTK_LIBRARIES}
)
add_executable(minimos_cuadrados src/minimos_cuadrados.cpp)
target_link_libraries(minimos_cuadrados
        PRIVATE
        ${OpenCV_LIBS}
        ${VTK_LIBRARIES}
)



add_executable(fusion_hdrfa src/fusion_hdrfa.cpp)
target_link_libraries(fusion_hdrfa
        PRIVATE
        ${OpenCV_LIBS}
        ${VTK_LIBRARIES}
)


add_executable(main2 src/main2.cpp)
target_link_libraries(main2
        PRIVATE
        ${OpenCV_LIBS}
        ${VTK_LIBRARIES}
)
# Inicialización automática de módulos VTK
vtk_module_autoinit(TARGETS main minimos_cuadrados main2 MODULES ${VTK_LIBRARIES})

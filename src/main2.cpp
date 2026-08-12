#include <vtkSmartPointer.h>
#include <vtkCubeSource.h>
#include <vtkPolyDataMapper.h>
#include <vtkActor.h>
#include <vtkRenderer.h>
#include <vtkRenderWindow.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkProperty.h>

int main() {
    // 1. Fuente de datos geométricos: Generación de la malla de un cubo analítico
    auto cubeSource = vtkSmartPointer<vtkCubeSource>::New();
    cubeSource->SetCenter(0.0, 0.0, 0.0);
    cubeSource->SetXLength(2.0); // Ancho en el eje X
    cubeSource->SetYLength(2.0); // Alto en el eje Y
    cubeSource->SetZLength(2.0); // Profundidad en el eje Z

    // 2. Mapeador (Traduce los datos geométricos en primitivas gráficas)
    auto mapper = vtkSmartPointer<vtkPolyDataMapper>::New();
    mapper->SetInputConnection(cubeSource->GetOutputPort());

    // 3. Actor (Representa la entidad física en la escena 3D y su apariencia)
    auto actor = vtkSmartPointer<vtkActor>::New();
    actor->SetMapper(mapper);

    // Personalización de propiedades visuales de la superficie
    actor->GetProperty()->SetColor(0.0, 0.6, 0.9);      // Tono azul científico elegante
    actor->GetProperty()->SetAmbient(0.2);              // Luz ambiental de relleno
    actor->GetProperty()->SetDiffuse(0.7);              // Reflexión difusa de la luz
    actor->GetProperty()->SetSpecular(0.6);             // Brillo especular
    actor->GetProperty()->SetSpecularPower(40.0);       // Concentración del brillo

    // 4. Renderizador (Gestiona actores, luces y cámara virtual)
    auto renderer = vtkSmartPointer<vtkRenderer>::New();
    renderer->AddActor(actor);
    renderer->SetBackground(0.12, 0.14, 0.18);          // Fondo gris oscuro profesional

    // 5. Ventana de Renderizado
    auto renderWindow = vtkSmartPointer<vtkRenderWindow>::New();
    renderWindow->AddRenderer(renderer);
    renderWindow->SetSize(1024, 768);
    renderWindow->SetWindowName("Laboratorio de Optica - Cubo 3D con VTK");

    // 6. Interactor (Control de mouse y teclado para navegar por la escena)
    auto renderWindowInteractor = vtkSmartPointer<vtkRenderWindowInteractor>::New();
    renderWindowInteractor->SetRenderWindow(renderWindow);

    // Inicializar y arrancar el ciclo principal
    renderWindow->Render();
    renderWindowInteractor->Start();

    return 0;
}
# Slice |U| + streamlines. Open case.foam, then Run Macro.
from paraview.simple import (
    GetActiveViewOrCreate, GetActiveSource, ColorBy,
    Show, Hide, GetColorTransferFunction, Render,
    Slice, Calculator, StreamTracer, Line,
)

src = GetActiveSource()
view = GetActiveViewOrCreate("RenderView")
view.InteractionMode = "2D"
display = Show(src, view)
ColorBy(display, ("POINTS", "U", "Magnitude"))
uLUT = GetColorTransferFunction("U")
display.SetScalarBarVisibility(view, True)

sl = Slice(Input=src)
sl.SliceType = "Plane"
sl.SliceType.Origin = [0.0, 0.0, 0.005]
sl.SliceType.Normal = [0.0, 0.0, 1.0]
Show(sl, view)
Hide(src, view)
ColorBy(Show(sl, view), ("POINTS", "U", "Magnitude"))

calc = Calculator(Input=sl)
calc.ResultArrayName = "Ux"
calc.Function = "U_X"
Show(calc, view)

# near-field streamlines
line = Line()
line.Point1 = [-0.3, -0.2, 0.005]
line.Point2 = [-0.3, 0.2, 0.005]
tracer = StreamTracer(Input=sl, SeedType="High Resolution Line Source")
tracer.SeedType.Point1 = line.Point1
tracer.SeedType.Point2 = line.Point2
tracer.SeedType.Resolution = 40
Show(tracer, view)
Render()
print("Slice coloured by |U| with streamlines.")

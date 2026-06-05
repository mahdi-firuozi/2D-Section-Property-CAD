# 2D Section Property CAD Suite

A professional, interactive 2D CAD application built from scratch using Python and PyQt6. Designed for structural and civil engineers, this tool provides a robust graphical environment to draw, edit, and analyze custom cross-sectional shapes, computing critical engineering properties in real time.

## 🚀 Key Features
* Interactive CAD Canvas: Built on top of PyQt6's GraphicsView framework, featuring dynamic grid snapping, infinite zooming, panning, and precise mouse coordinate tracking.
* Advanced Section Property Solver: Computes cross-sectional area, centroid location ($x_c, y_c$), centroidal moments of inertia ($I_x, I_y, I_{xy}$), polar moment of inertia ($J$), and principal moments/axes ($\theta_{deg}, I_{max}, I_{min}$).
* Boolean & Custom Geometry Support: Integrates with the Shapely geometry engine to handle complex multi-polygon operations, holes, and shape unions.
* Modern Desktop Architecture: Follows clean UI/UX guidelines with organized toolbars, side-dock controllers, live engineering result tables, and automated input validation.

## 🛠️ Tech Stack
* UI & Graphics Framework: PyQt6 (Core, Visuals, and Event Dispatching)
* Computational Geometry: Shapely, Linear Math Functions

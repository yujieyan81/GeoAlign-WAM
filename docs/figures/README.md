# GeoAlign-WAM architecture v1

2026-11-03: initial source-grounded diagram. The solid path shows available policy inputs and the main world/action outputs. Dashed arrows show the training auxiliary objective; they are not extra ground-truth inference inputs. RGB passes to the VAE alongside calibrated base-frame pointmaps (the geometry box represents formation of the paired RGB/XYZ input). Both MoT experts receive text conditioning. A VLM is not used. The alignment head also has an optional experimental inference mode documented in METHOD.md.

The architecture is implemented; its performance benefit is a research hypothesis pending final evaluation. No illustrative scene is presented as an experiment. Source: architecture.spec.json, rendered with ARIS FigureSpec.

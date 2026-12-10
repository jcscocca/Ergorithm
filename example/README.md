# Pages Ergorithm wrote

![Twelve pages Ergo wrote](gallery.jpg)

![A pelican riding a bicycle](pelican.webp)

Each is one HTML file from one prompt of two or three sentences, with no libraries. We kept the first try, except for the neon city's one added line of styling, and except that the snow globe and the paper plane were cut off by our limit of 60,000 tokens, so they got a second with more room. Those two were written side by side, at 34 tok/s each with drafting, and the rest up to four at a time, at 17 to 22. About three quarters of the tokens are thinking.

| Page | Tokens | Minutes | How it turned out |
| --- | --- | --- | --- |
| [Black hole](black-hole.html) | 39,888 | 37 | Works. Drag to orbit, scroll to move closer |
| [Mandelbulb](mandelbulb.html) | 52,505 | 41 | Works. Fly into it, or change its shape with sliders |
| [Neon city](neon-city.html) | 52,776 | 48 | Covered by an empty error box until we added one line of styling. The file here has that line |
| [Mechanical watch](watch.html) | 45,149 | 44 | Works, and the gears turn at the right speeds. The case cuts off part of the balance wheel |
| [Block-building game](voxel.html) | 40,699 | 35 | Works: walk, jump, break and place blocks. The world is small |
| [Colliding galaxies](galaxies.html) | 40,580 | 35 | Works, but they fly apart after they meet, and the centers are too bright |
| [Retro desktop](desktop.html) | 46,910 | 41 | Paint, Minesweeper, a text editor, a calculator and a terminal all open and work. The calculator can't start a sum with a bracket |
| [Lighthouse](lighthouse.html) | 40,538 | 37 | Works. The beam comes away from the lamp when it points sideways |
| [Pinball](pinball.html) | 52,826 | 48 | Works. Needs a tall window |
| [Snow globe](snow-globe.html) | 60,369 | 29 | Works: turn it, zoom in, shake it. The church's cross floats above it |
| [Paper plane](paper-plane.html) | 45,683 | 23 | Works: seven rings, rising air, and a meadow to land on. The mountains are more like hills |
| [Pelican on a bicycle](pelican.html) | 31,906 | 32 | Works, and its feet turn the pedals |

An older one: [a Rubik's Cube](rubiks-cube.html) that scrambles and solves itself, from one sentence (27,815 tokens).

The 20 other older ones are in [example/more/](more/), from five prompts of one or two sentences, written on December 6 and 7 by earlier builds of the same 3-bit Ergo. Unlike the pages above, some load a library from a CDN. All worked except the last solar system, which an error box covers.

| Prompt | Pages |
| --- | --- |
| A Rubik's Cube that scrambles and solves itself | [1](more/tfqb-rubik-scramble-1.html), [2](more/tfq-rubik-scramble-1.html), [3](more/t11b-rubik-scramble-1.html), [4](more/t11-rubik-scramble-1.html), [5](more/t12-rubik-scramble-1.html), [6](more/t19-rubik-scramble-1.html) |
| Chess with every rule | [1](more/tfqb-chess-1.html), [2](more/t11b-chess-1.html), [3](more/t12b-chess-1.html), [4](more/t19b-chess-1.html) |
| A spreadsheet with formulas and SUM | [1](more/tfq-spreadsheet-1.html), [2](more/t11-spreadsheet-1.html) |
| Snake | [1](more/tfq-snake-1.html), [2](more/t11-snake-1.html), [3](more/t16-snake-1.html), [4](more/t19-snake-1.html) |
| The solar system | [1](more/tfqb-solar-system-1.html), [2](more/t11b-solar-system-1.html), [3](more/t16b-solar-system-1.html), [4, failed](more/t19b-solar-system-1.html) |

The neon city as Ergo wrote it, before our added line, is [example/more/neon-city-as-written.html](more/neon-city-as-written.html).

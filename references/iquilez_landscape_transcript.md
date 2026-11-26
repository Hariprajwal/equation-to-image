# Iñigo Quilez — "I painted a Landscape with Mathematics" (Transcript & Reference)

- **YouTube Video:** https://www.youtube.com/watch?v=BFld4EBO2RE
- **Shadertoy Live Code:** https://www.shadertoy.com/view/4ttSWf ("Rain Forest")
- **Companion Interview:** ARTpublika Magazine — *Math + Programming = Art: Iñigo Quilez wants you to know just how beautiful math can be*

## Key Engineering & Mathematical Takeaways

1. **Piecewise $C^1$ Cubic-Hermite Noise Tiles:** Instead of a high-degree global polynomial, tile space into $1\times 1$ squares with deterministic fractional hashes at corners and cubic Hermite (`smoothstep`: $3t^2 - 2t^3$) interpolation so partial derivatives are zero across edges.
2. **Pythagorean-Triple fBm Rotations:** Rotate each noise octave using integer triples like `(3, 4, 5)` or `(8, 15, 17)` (`mat2(3, 4, -4, 3) / 5.0`) to break grid alignment without `sin`/`cos` overhead.
3. **Analytical Normals & Chain-Rule Sculpting:** Compute exact partial derivatives $\partial F/\partial x, \partial F/\partial z$ analytically, and propagate cliff sculpting (`smoothstep` height lift above 500m) via the calculus chain rule.
4. **Soft Shadow Ray Ratio:** Estimate penumbras via $R(t) = d(p + t\mathbf{L}) / t$, taking the minimum smoothstepped ratio along the sun ray.
5. **3-Channel Beer-Lambert Atmosphere:** Independent RGB exponential decay $e^{-\sigma_c t}$ creates realistic blue mid-distance aerial perspective fading to monochrome grey.
6. **Synthesis-Time Band-Pass Terrain Filtering:** Omit 7 noise octaves spanning 64m–0.5m when placing trees so foliage sits naturally rather than jittering on micro-rocks.
7. **Infinite Forest from 1 Ellipsoid Approximation:** Tile $(x, z)$ into 2m cells, jitter centers, and use `k0*(k0-1)/k1` (avoiding degree-6 exact ellipsoid roots) distorted by 3D squared noise, blending tree normals 2:1 with underlying terrain normals.
8. **Low-Pass Gradient Cloud Scattering Trick:** Compute volumetric cloud shape with all fBm octaves, but compute lighting gradients with only **4 octaves** — mimicking soft multiple internal light scattering at zero extra cost.
9. **Single Composed Function:** Every geometric, lighting, material, and post-processing step composes into one pure continuous function $f(x, y) \rightarrow (R, G, B)$.

## ARTpublika Magazine Highlights

> *"Just as you use words to make poetry or words to do the reporting of the morning, you can use maths to do the reporting or you can use them to do something beautiful."* — Iñigo Quilez

> *"It gives me total satisfaction when I find something new and think: I'm the first human ever who has been in this particular place of intellectual activity. No one has done this cosine plus logarithm equals a fern, or an oak tree."* — Iñigo Quilez

---

## Full Timestamped Transcript (Chapter-Indexed)

### [00:00] Intro

**`00:00:00`** hi welcome back certainly glad you could join me today my name is Inigo kiles and I thought that today we would do a fantastic painting that it's lot of fun not by using traditional paint or brushes or digital ones but by using mathematics instead that's right indeed we will Define colors and shapes through formulas that when composed together into one large formula will result in

**`00:00:23`** this mathematical painting that you see so I tell you what let me run all the formulas across the screen that you will need to do this painting along with me today and while I do that let me assure you that painting with maths is not difficult if done one step at a time as we are going to do today and it's most definitely lots of fun so let's erase all this mathematical paint to get the

**`00:00:46`** canvas ready to go so we can start from

### [00:48] Basic Polynomial Surface (Piecewise Smoothstep Noise)

**`00:00:48`** the beginning plotting a 2d surface F that is just some linear function of X and C the two horizontal coordinates of space as you see I'm using Y for the direction today and I hope I don't annoy the viewers that are in the Cup team too much now such a linear function is a polinomial of degree one but if we progressively increase the degree of the polinomial we can provide our surface

**`00:01:14`** with more and more undulations and this is great as a first sketch for the terrain but to paint a complex terrain with thousands of hills and tiny bumps this polinomial would need thousands of terms of increasing degree which we need to avoid because because that's expensive to evaluate and difficult for the computer to plot so instead we are going to make the

**`00:01:37`** terrain a pie wise function such that we will assign a unique but small and manageable polinomial to each 1ex one Square Tile of the [Music] domain I'm only showing four such tiles here but the domain of the function is infinite of course now in order to ensure that all these polinomial tiles connect nicely to

**`00:02:00`** each other we will construct them in this form which is a polinomial of degree 3 in four parameters a b c and d where each parameter corresponds directly to the functions height at each one of the four corners of each tile so by sharing the coefficients at the vertices of the tiles we can ensure the connectivity of all the polinomial we make these coefficients

**`00:02:26`** look random by taking the integer coordinates of each vertex I and J dividing them by some irrational number such as Pi Computing the fractional part and that's what the curly braces mean here multiplying them by 50 and then combining them together and Computing their fractional part yet again now using this particular expression is not critical and you can

**`00:02:50`** replace it by any function that shuffles I and J sufficiently and produces a randomly not looking value for each vertex on the other hand these polinomial components here are intentional and force the derivatives of the surface along the connecting edges to be zero so they always match across neighboring tiles without them we would have a

**`00:03:14`** continuous surface at not a smooth one and speaking of tangents let me degress a little bit here to talk to you about this s shape that runs from 0 to one because when we generalize it to run between any arbitrary points A and B we call it smooth step and becomes one of the most useful mathematical brushes that we have you will see it today applied multiple times in the form of

**`00:03:40`** capital S of a BX and since I'm talking about useful mathematical brushes functions like f that ulate both smoothly and randomly are usually called noise and are very important in the making of visual effects for films which are often based on heavily artd directed mathematics and so noise shows up everywhere from the creation of clouds

**`00:04:06`** and smoke to vegetation and mountains surface detail and dirt and almost

### [04:12] Fractal Surface (FBM & Pythagorean Rotations)

**`00:04:12`** anything so let's give it a proper name in this video and refer to it with capital N from now on so we can use f for the function of the terrain itself that we are designing which we are going to continue to work on and add some detail to make it more like an actual terrain so let's pack the X and C coordinates of space as a 2d Vector p subx c and then compress another noise

**`00:04:36`** function horizontally by multiplying P by two and then squashing it vertically by a factor of two as well to keep its features undistorted next we rotate it so the two functions domains do not align to each other the angle of rotation is arbitrary and not important so I will just use the Pythagorean triple 345 to Define one I often use this triple or 815 17 or some

**`00:05:02`** other of the small Pythagorean triples as a way to quickly fill up rotation matrices without resorting to SS and cosiness all right the last step here is to add this scaled and rotated polinomial back to the original one to create new ulations on it this is why preventing the alignment of the two functions was important and so we will repeat this a few times with larger and

**`00:05:29`** larger compression squashing and rotation factors in order to get smaller and smaller ulations which provide finer and finer detail for our surface and yes if this process of summing undulating waves of different frequencies made you think of a forer series or a discrete cosign transform then you are definitely having a good intuition here and you should check a

**`00:05:52`** link I left in the description of the video to an article where I do a frequency analysis of this summation and explains why it does res assemble a Terrain in fact let's start now evaluating the function in its whole domain and scale this domain by 2,000 and the range of the function by 600 so from now on one unit of space equals about 1 M so we can sculpt the terrain

**`00:06:16`** in a more intuitive way also I will reserve the uppercase F for the canonical non-scaled fractal Su because we are going to be using it so many more times today

### [06:28] Key Lighting (Analytical Normals & Soft Shadows)

**`00:06:31`** okay with that in place let's now change gears and paint some lighting starting with our strongest light or the key light the sunand we will use the derivatives of f as a way to determine which areas of the surface are facing towards or away from the sunand concretely our surface F will have a derivative with respect to X which gives us the slope and tangent in

**`00:06:56`** the X Direction and the derivative with respect to Z which gives us a slope and a tangent in the C Direction now the cross product of these two tangents is perpendicular to the surface so let's call it the normal vector and note that it is exactly the direction of this Vector that we should compare to the sand Direction here in yellow with a DOT product in order to determine whether

**`00:07:18`** the sand is Illuminating the surface or not concretely on the left side of this hill both are pointing in the same general direction so the dot product is close to one which means that this must be the Sunny Side of the hill but as we move towards the right side of the Hill the two vectors agreement and hence their dot product decreases until it becomes negative indicating that this

**`00:07:43`** portion of the hill is in the shade so if we take the dot product and when positive multiply it by Brown then we will get a color within a palette of shades of brown that we can assign to each point on the surface and finally start getting some sense of volume for the terrain and while this is a great start the image is still too busy and

**`00:08:07`** difficult to read I think but painting some shadows will help with that so let's define a function sh that returns zero when there is an intersection between the line of sight to the sunand that starts at p and our polinomial surface and that returns one when there isn't any such intersection then when we multiply our surface color with it we can finally see

**`00:08:32`** shadows and with them the largest structures of our terrain as we want it making it easier to understand its overall shape but let's now replace sh ofp by something better something that creates a transition zone between zero and one instead we do that by constructing a new function R of T that is equal to the signed distance from any point in the

**`00:08:56`** terrain F to a point in the line T units away from P all divided by T the minimum of R smooth Ste to the range 0 to1 will be a pretty good estimation of the penumbras cast by the terrain see how we get now beautiful soft Shadows very

### [09:15] Atmospheric Coloring (3-Channel Beer-Lambert Haze)

**`00:09:16`** nice however like most fractal structures the physical scale of this terrain is currently a bit ambiguous without any trees or humans for reference even after rotating and scaling the main of our terrain function to get a closer look at it viewers still can't possibly know if these are large Hills that are very far or tiny bumps that we are very closely looking

**`00:09:40`** at to fix this we are going to compute a decaying exponential of the distance to any point on the surface T and use it to mix in some gray into our surface color so that we gradually reduce the contrast and saturation in the most distant parts of the painting which is what happens when you look at a real landscape and indeed we finally do have a sense of scale for the terrain don't

**`00:10:06`** we now of course we can and should play with the attenuation factor of our exponential brush and decide how hazy or clear we want our landscape to be today all options are open and will look beautiful and actually that's no coincidence exponentials do model the transmittance of light in the real atmosphere very well and while our paintings don't need to be be faithful

**`00:10:29`** to reality sometimes it's just convenient to learn from nature itself all right something fun now let's replace this exponential with three different exponentials one for each of our red green and blue color channels that way by adjusting the three damping constants independently we just gave the atmosphere a beautiful blue tint in the midle range distances before it becomes

**`00:10:55`** gray or monochrome here at the back

### [11:00] Composition and Cliffs (Chain-Rule Sculpting)

**`00:11:00`** great now that we have the terrain math done let's lock the composition of the piece by choosing a good section of this infinite terrain to frame into after scouting for a bit by rotating and translating the surface I found this location with only two depth layers with this heel popping out as a foreground element well separated from the background which I think makes it very

**`00:11:23`** photogenic but the choice of location is totally up to you choose one that you like and don't fall for advice about mystical Spirals and perfect compositions that only work by moving and stretching the spiral after the fact or most irrationally sacred golden ratios supposedly linked to the beauty of the universe or whatever all I'm saying is just go with what feels right

**`00:11:46`** to you for example even though I like the location I think I want something a bit more dramatic so let's sculpt a cliff in it by using the function C which takes everything above 5 500 M with a smooth step and then pulls it up by some extra 90 M but of course doing so changes the derivatives of the terrain which in turn

**`00:12:10`** we needed for lighting so we will compute the derivatives of the new Surface by using the chain rule which involves the derivative of the smooth step sculpt operation and the derivatives of the terrain itself before we applied it okie dokie so now that we have our

### [12:28] Light Direction (Sun Angles & Silhouettes)

**`00:12:29`** framing locked we can continue working on the painting's composition which means we have to make more decisions and the most important destinition of all is where the sun is in the sky and what we want the lighting to look like so first if we describe the sun's direction or position in the sky s in spherical coordinates let's push Theta close to Pi halves so the sun is low and gives us

**`00:12:54`** long dramatic Shadows from there let's now explore how different values of five affect the composition for example at this very moment the light comes from the left and a bit to the front but if we rotate it to the right side then we have a different set of Shadows although in this case we lose the nice separation that we had between the front Hill and the background Cliffs if on the other

**`00:13:19`** hand we rotate the light to the back we split the painting in a dark and a bright area which I don't like personally so I settled on a sunand coming from on the back left side this illuminates both parts of the foreground and the background but still keeps them separated thanks to the atmospheric coloring that we painted it also creates these very cool Silhouettes in the front

**`00:13:42`** Hills here and in the background Cliffs here but again this is all up to you this is your little mathematical world and you can do anything you want in it so just have

### [13:53] Sky (Gradient & Procedural Cloud Layer 1)

**`00:13:54`** fun and so next we will paint a pretty sky for our world we start by making the background of the canvas blue and then we use a linear function of the vertical component of the direction of each point in the canvas Fe so that the upper part of the sky get darker and more saturated than those closer to the Horizon then we are going to place a horizontal plane at about 2 and 1/2 km

**`00:14:20`** in altitude and evaluate the same polinomial function that we used for the terrain surface on it but with a different scale then we remap it's negative 1 to positive one range into 0 to1 with a smooth step and display it as Shades of Gray now we use the value of the polinomial to drive a weighted color average where small values of the

**`00:14:45`** polinomial mapped to Blue and large values mapped to White which creates some happy little clouds in the sky pretty cool although a sky this hay would never produce the strong light and shadows that we painted in the terrain so let's clear up the sky a bit just like so which is very easy since we can control both how large the clouds are and also how fuzzy or sharp their edges

**`00:15:11`** are by changing the parameters of the smooth step and as you can see we keep coming back to our friend the smooth step function but anyway let's now soften this clouds by reducing their contribution to 40% in the color mixing formula and lastly we scale the domain of the function by two so the clouds become twice smaller just like that and

**`00:15:36`** since we know that we will be painting more layers of cloud on top I don't think we need to add more details to this one so let's stop there move on and

### [15:42] Fill Lighting (Skylight & Warm Terrain Bounce)

**`00:15:45`** quickly adjust the overall contrast and saturation of the painting before adding any more lighting and details that's because I feel the image is a bit too flat right now so I'm going to make it more vibrant and contrasty by using well wait for it a smooth step again the smooth step makes the dark colors darker and the bright ones brighter pretty much like you would do when adjusting color

**`00:16:08`** Curves in a photo editing program very cool now let's take care of these large patches of flat color here because even though these areas can't be reached by the sun they shouldn't be in complete darkness but partially illuminated by the sky's blue light an effect that should be strongest when the surfaces are f facing directly to the sky so let's capture that idea and the

**`00:16:33`** light by taking the normals vertical component scaling and biasing it by a half and then multiplying it by the sky's blue color and finally adding it to our lighting formula so much better indeed by the way the 10 Factor here in the formula is because over time I realized that this ratio of sunlight to Skylight produces realistic lighting now while we finally see some detail in

**`00:17:03`** the shadows I still think we don't have enough definition especially in the cliffs here so let's brighten the map even more by considering not only the light coming from the Sun but also that coming from the nearby areas of the terrain that are strongly illuminated by the sun in that bouncing effect the sunlight not only has changed to approximately the opposite direction

**`00:17:25`** let's call it B but also has gotten multiplied or tinted if you want by the brown color of the terrain itself so there we are see again the difference between before and after applying this warm bounce light coloring very

### [17:42] Grass (Normal-Based Material Mixing)

**`00:17:42`** nice all right with the composition locked now it's when we start making this painting pretty so I'll tell you what let's split the color formula between material and lighting colors for convenience and now add some basic grass layer to the material by mixing some green into the current brown color that we have with our usual color mixing formula that is driven by the vertical

**`00:18:04`** component of the terrain normal composed with a smooth step in order to isolate flat areas where the grass can grow it is that easy and of course we can and should experiment with changing the parameters of the smooth step to control how much grass coverage we want but today let's actually not spend too much time tweaking that because once we cover most of the terrain with trees this

**`00:18:27`** layer of green will be there only as a vague indication of a grassy

### [18:31] Tree Sculpting (Band-Pass Terrain, Domain Tiling & Ellipsoid SDFs)

**`00:18:31`** ground but before we paint trees I think I wouldn't actually expect trees to grow in such a rocky terrain like the one we have here so what about we filter out some of these undulations say those in the range of 64 to half a meter which is approximately the scale at which vegetation happens and because the serious that we used to construct the surface F doubled frequency with each

**`00:18:56`** term all we need to do really is just omit the right seven terms that span that 64 to half a meter wavelength range there we go the effect is similar to band pass filtering the terrain signal but we are doing it at synthesis time which is easier than doing it after fact anyway now we are finally ready to plant our trees so let's start by dividing the X and C coordinates of

**`00:19:24`** space by two and rounding the result down to the closest integer this tiles space into squares of 2 m where m is the two dimensional index of each tile with it we can compute the center of the tile and with the terrain surface evaluated at that Center we can create a unique local coordinate system for each tile W and finally in this coordinate system

**`00:19:50`** we can evaluate a spheres sign distance function with a radius close to one now let me talk about what just happened here because even though we just painted millions of spheres in the canvas unlike traditional painting or even unlike traditional computer Graphics where each tree needs to be painted one at a time here we are only evaluating one sphere as part of our large mathematical

**`00:20:16`** painting but because of the tiling of the coordinates this one sphere function has become periodic and covers the whole Space creating infinite detail but while that's fantastic nature is rarely as perfectly periodic and regular as what we have here now so let's add some variation similarly to how we randomized our terrain polinomial we take the two-dimensional index of each

**`00:20:44`** style make it onedimensional take the fractional part of their division by two irrational numbers multiply that by itself and take the fractional Parts again this is clearly a bit of an arbitrary function again so feel free fre to design your own all we need is something that feels random because with it we are going to shift the center of the sphere by plus minus half met within

**`00:21:06`** its 2x two tile in order to make these field of trees look less regular great now let's stretch the Spheres vertically into ellipsoids so we get something that looks less like big bushes and more like trees this seems simple but there is an interesting technical catch here the implicit equation of an ellipsoid that is most natural is not a distance field

**`00:21:31`** making it very inconvenient for rendering on the other hand the actual SDF of an ellipsoid requires solving a degree 6 equation which has no closed form in radicals and numerical solvers have problems with but the SDF of symmetric ellipsoids like the ones we probably need today can however be solved analytically with a quartic equation but that turns out to be too

**`00:21:55`** slow for us so in this painting I'm using this other approximation that I developed that is completely robust and efficient enough in any case let's now move the center of the ellipsoids up so their lowest part sits on the ground so we get to see more of a tree shape however this introduces some problems here in the cliffs because all

**`00:22:20`** the ellipsoids that were hidden under them are now poking out can you see them that feels wrong but we won't erase them yet and let them then be instead we can take care of them later when we have finalized painting the trees and instead let's go fix another thing that is really bothering me which is that the ground here between the trees feels too bright given that in such a dense forest

**`00:22:42`** I would expect very little of the ambient light to make it down there so let's bring up the color formula again and compute a smooth step of the altitude to isolate the valleys from the cliffes and multiply it by the ambient light to reduce it by 80% and in fact for the same reason we will also modify the lighting formula of the trees but with a linear function that

**`00:23:06`** goes from zero at the bottom of the ellipsoid to one at its center with it we also indicate that not much of the light makes it to the lowest parts of the forest and yeah indeed this looks so much better now so now let's work on giving this Forest a more organic feel to it as a first step we will change the high height and the width of each tree by

**`00:23:30`** using the same pseudo random function that we designed earlier but with a different offset so we decorrelate the random sizes from the random threee positions indeed different offsets produce different sets of random values but they are all equally good as you can see so it doesn't matter much which values we pick however once we have chosen some it can be crucial to commit

### [23:53] A Story of Painting with Maths Professionally (Pixar Brave)

**`00:23:53`** to them I learned this the very hard way when I was working at Pixar generating mathematic art for the movies so the story is that I based the look of the vegetation of the film that we were making on the randomness generated by such an arbitrary number like we just did which I made equal to my phone number because why not now that was all fine and dandy until the day I changed

**`00:24:16`** to a new carer and phone number with it and I felt the urge to update the formula accordingly this should have not been any problem since the new Randomness generated from it was as valid of a Randomness as the old one but well the truth is everyone freaked out when tens of film shots that had been approved already for the big screen suddenly

**`00:24:37`** looked all different overnight it was Crisis time and while in the end we did actually and unexpectedly keep the new phone number the moral of the story is still to always be extremely careful if you play with arbitrary formulas and numbers in a professional

### [24:52] Tree Lighting and Coloring (3D Noise Distortion, 2:1 Normal Blend, Multi-Species)

**`00:24:52`** context anyways back to our painting and to finish sculpting the trees we will now use an noise function like the one we designed for the terrain surface but in 3D and we will Define it over the whole space p rather than just in the local coordinate of each Tre W then we Square it to make it a bit more spiky and we add it back to the ellipsoid function this distorts its silhouette

**`00:25:16`** into something more organic and no longer perfectly smooth and geometrical and with the right scaling for it it will make all the ellipsoids look like happy little trees just like that actually the fact that we don't need to recreate botanically accurate trees but only get something that looks like trees is really important here please don't miss the forest for the

**`00:25:38`** trees and don't fall into the Rabbid hole of painting with super detailed mathematical or procedural Branch systems or anything like that all we need really is just the illusion of trees but because they cover the whole terrain like a carpet we no longer get to make out the shape of the terrain and The Hills And The Valleys in it so let's improve this by tweaking the lighting on

**`00:26:00`** the trees which is currently happening through their SDF gradient or Surface normal and subt The Tweak is to linearly combine it with the normal of the terrain on which the tree grows N Sub F say in a 2:1 ratio this makes the normals of the trees partially reflect the orientation of the terrain and now because the dot product

**`00:26:25`** at the core of our lighting equations is a linear operator linearly combining the normals of the tree and the terrain in this way is equivalent to linearly combining the terrains and trees individual Lighting in the same 2:1 ratio or in other words the lighting on the trees now will partially look like that of the underlying terrain revealing its shape check inde it how much better

**`00:26:47`** it looks now and while we are at it let's also take the dot product of the normal and the view direction to select the three Silhouettes raas it to the fist power to make the selection sharper multiply it by light yellow and by the vertical ramp Lambda that we created earlier so the selection Fades at the bottom of the trees and finally we add it to the tree

**`00:27:11`** color to create these beautiful highlights the cool thing is that because we are letting some of the terrain's surface normal leak into the trees these highlights are also capturing some of the beautiful silhouettes of our Hills giving us a better understanding of the different layers of depth that we have in the painting lovely this is going really

**`00:27:35`** great but now it is time for us to make some big decisions indeed when I was at this point in the painting I realized that I had to pick a season for it I quickly sketched some winter colors which looked beautiful and also some fall colors which were also very nice but that's when I thought that these ellipsoidal trees really feel like the trees you

**`00:27:57`** would find in a rainforest more than Alpine trees and because I didn't want to paint new trees over I decided to stick to vibrant rainforest greens and move on but once it's decided that we go with greens it's also clear that it can't all be just the same green everywhere nature uses Rich color palettes so let's do the same and add some color variation to our

**`00:28:21`** forest we start by generating a random number again by dividing the index of each tree in the grid by pi and shuffling its fractional Parts a bit then we compose it with a smooth step and use it in our usual linear color combination formula such that we give some of our happy little trees a yellow tint now let's keep adding color richness and invoke the fractal noise

**`00:28:45`** function that we created earlier but limited to four terms so it is smooth then we tune its sharpness with a smooth step and let it drive the mix of the base green color with some ochre and let me put a magnifying glass here so we can see this change better beautiful lastly we will use the same fractal noise but scale differently make

**`00:29:10`** it almost binary with a very sharp smooth step and then use it to make some of the trees dark green and also taller and thinner indicating that there is a second species of tree here competing for space great but what I'm noticing now is that here in the background these patches of dark trees became too distracting so let's smoothly undo the

**`00:29:33`** effects of the last brush Lambda 3 by multiplying it by one minus a smooth step of the distance to each tree that looks much better now that's in it okay now we have to switch gears and

### [29:48] Highlights (Blinn-Phong / Fresnel Grazing Specular)

**`00:29:50`** do some computer Graphics but bear with me it will be short and definitely worth it so the thing is we need to add some highlight lights to our painting so it feels more realistic because all real surfaces behave a bit like a mirror and reflect the sunlight back to us when the orientation of the surface the sunand and with the viewers are correctly aligned relative to each other for

**`00:30:12`** example when the incoming sunlight hits our Cliffs it will bounce along its normal in the reflected Direction R which we can compute with a DOT product and some geometry we can then measure how much of that light is actually coming straight to us the viewers V with another dot product informing us of how much white paint we should add to the

**`00:30:32`** canvas we also raised it to the ninth power so that the white Fades rapidly away when the alignment is not perfect then we make all these highlights more intense when the sunlight is mirrored at a shallow angle much like the road can blind you when you are driving and the Sun is low in front of you we do this with another dot product and the square root raised to

**`00:30:55`** the fist power and letting as much as 95% of the Highlight intensity depend on it now these formulas and values are not arbitrary but common practice in contemporary computer Graphics because they are really great approximations to how real light and materials behave in nature and while following them is definitely not mandatory for making beautiful images I wanted to give you a

**`00:31:19`** bit of a sneak peek to the kind of math you would be programming if you were a rendering engineer working on Films or computer games but also look in it and these gorgeous highlights that we just got for our trees and cliffs and speaking of cliffs let's go revisit those trees that were under the cliffes that were creating some ugly and distracting patterns earlier because it

**`00:31:41`** seems to me now that after we randomize their sizes and positions everything looks now pretty organic to me and pretty much like vegetation so why not pretend these are some little bushes that live up there in the Cleaves and welcome them to our painting because we don't make mistakes here we just have happy accidents all right let's work now on

**`00:32:03`** fixing and finalizing the overall look

### [32:05] Color Touchups (Power Grading, Sun Glare, 20th-Root Vignette)

**`00:32:06`** of the painting for example I feel the vegetation above the cliffs is too bright so let's select the highest elevation points in the terrain with a smooth step of Y and then multiply the color of our trees by one minus half of that so that we darken them by 50% I also feel I want to adjust the lighting of the foreground trees and separate a bit the parts Under the Sun

**`00:32:32`** from those in the shadow so we will take a smooth step of the distance to each point in the painting and subtract it from Two and multiply it by the Sand's contribution see the difference now these were very localized twixs but now let's do some Global color adjustment like taking the painting as a whole and raising its red green and blue color channels to the powers of 1 0.9

**`00:32:57`** and 1 or in other words we leave the red and the blue channels of our painting unchanged but we pull the middle greens up which makes our vegetation feel a bit more translucent and Lush we also add a little bit of blue to create a sense of a thicker atmosphere which also desaturates and makes the image feel a bit more natural although this is totally up to you and your own

**`00:33:23`** taste speaking of taste I often like adding a bit of a photographic F to the painting like this we consider the vector that points towards each element of the canvas and compute its dot product with a Sun's direction to get a sense of the proximity of the sun to which point on the canvas if the dot product is positive we eras it to the fourth power and multiply it by orange

**`00:33:45`** over four before adding it to the canvas color this simulates the sangler that often happens in real photographs and film although I'm keeping it soft in intensity and hence the division by four because I don't want want to overdo it and grab too much of the viewer's attention and on the topic of attention let's guide the viewer's eyes a bit towards the center of the image like

**`00:34:09`** this we multiply the painting by a parabola that has its zeros at the edges of the picture and reaches a maximum of one at the center then we multiply it by a similar Parabola that runs vertically across the screen then we take its 20th route so we flatten it towards one and finally we scale an off it by a half darkening the borders of the painting as we wanted here's the difference before

**`00:34:32`** and after applying this effect and now to finish the landscape let's paint some new and more realistic clouds on top of the ones that we already have or rather than paint let's sculpt them so we convey volume more

### [34:48] Clouds (Volumetric Ray-March & Low-Pass Gradient Scattering Trick)

**`00:34:50`** easily so let's start by building a solid block of clouds through a thin but infinitely wide box at 900 m altitude then we add threedimensional noise to it which will open big holes in the cloud volume just like we did open gaps in the three epids the cloud colors right now are a direct black to white mapping of the dot product between the sunlight Direction

**`00:35:14`** and the gradient of the cloud density and yes we will improve this in a moment but regardless the clouds won't feel well integrated with the rest of the scene until we compose them with the same atmospheric coloring and the three color exponential shs that we used for the terrain and the trees also before we continue sculpting we need to make sure that the clouds

**`00:35:36`** feel fluffy we do this by changing the plotting algorithm which currently finds the Z level set or ISO surface of our Cloud density function and then applies our coloring and lighting formulas to it so instead we will accumulate Cloud density and color along all the level sets as our line of sight crosses them and this is what that looks like beautiful isn't

**`00:36:00`** it but still Mandel bro noticed that clouds are not spheres and that their Silhouettes are not smooth but fractal and he was right that's exactly why we are now going to increase the realism of this adorable clouds through the same techniques that we used for the terrain where we add multiple layers of noise of increasingly higher frequencies and lower

**`00:36:21`** amplitudes beautiful however as I painted this on the canvas I've applied a trick that I need to disclose so let me explain this is what our fractal clouds look like without the trick when we use their density gradient straight for illumination purposes as we have done for trees and terrain indeed clouds in reality look much softer than this because the light inside of them bounces

**`00:36:45`** around and scatters multiple times smoothing out all the features and leaving only the overall shape of the cloud for us to see but we won't simulate any of that and instead the trick will be to kind of low pass filter the cloud density gradient we do this by only using four components of the fractal noise when Computing the gradient instead of using

**`00:37:06`** all the components that we are using when we compute the shape this softens the gradient and with it the lighting and makes the clouds look so much better indeed and I also think they look better when we change the scale of their domain to make them twice as large and with that let's go and work now on the lighting first we increase the contrast by

**`00:37:32`** changing the scale and the bias in the dot product then for every point in the cloud we will evaluate the density field at a second point a few units away towards the sun in search of negative density values that indicate the presence of a cloud at that location that could be obscure in the sun we capture such negative densities with a

**`00:37:54`** smooth step which also helps us control the sharpness of the trans iion between light and shadows and then we multiply it with the Sand's contribution and look at that it's starting to look really sweet great it's time to think about what other light sources besides the Sun could be Illuminating our clouds and the sky comes to mind right away naturally

**`00:38:17`** so let's take the vertical component of the normalized cloud gradient map it linearly to the 0 to1 range multiply it by Blue and add it to our Cloud color because we want the up facing areas of the clouds to be most exposed to the Skylight we will also tint the bottom of the clouds in green since the Trees of the terrain should reflect some green light upwards so we can just reuse the

**`00:38:42`** same formula and modify it for downwards pointing gradients and for green color lastly we multiply the color of the clouds by a linearly decreasing function of their density so we darken their interior and I think we should also add some glare to the clouds that are closest to the Sun so let's use again a DOT product raise it to a big Power and modulate the

**`00:39:10`** amount of orange that we add to the cloud color and because I think that these happy clouds look beautiful already I think we should move on and finish off the painting with some Cloud Shadows on the terrain now honestly we could just paint some dark arbit blobs over the terrain and that would definitely work but instead this time we are going to

**`00:39:33`** let the mathematics that we already developed do the painting for us so first we construct the line going from each point p in the landscape towards the Sun and we intersect it with a horizontal plane placed at the same height as the clouds then at that intersection Point Q we compute the cloud density function and pass it through a smooth step to isolate

**`00:39:53`** negative values which we can then multiply with the sand coloring function of the trees and rocks in order to cast the Shadows on them of course we can control the size and the softness of the penumbras with the parameters of the smooth step and I personally like the painting best with only a gentle Shadow effect so I will leave the parameters

**`00:40:16`** there now because these Shadows are planner projections of the actual Cloud density function if we shift its domain either horizontally to displace the clouds or vertically to change their shape ape then the Shadows on the terrain will follow and do the right thing automatically which is super

### [40:32] Conclusion (All Formulas Composed Into One f(x,y) -> RGB)

**`00:40:34`** cool and with that we finished the painting and while clearly this isn't the most masterful landscape painting that you have ever seen I find the fact that we painted it all with mass quite beautiful in itself if you ask me remember that all individual color lighting and shape formulas that we designed are actually composed into one large and singular function that is

**`00:40:57`** responsible for returning a red green and blue color triple for any XY point in the canvas actually besides the painting itself all the explanatory diagrams and plots and animations that you have seen in the video are also painted with mass and part of the paintings formula making it a mathematical video more than a mathematical painting perhaps except for

**`00:41:19`** my face and the text overlays of course um also there is a whole other layer of mathematics going on in order to get the computer to plot all these formulas into the screen which has to do with computer Graphics so we won't touch on that today but all of this to say that it took me quite some work to make this video so thank you so much to all the fine people who support me on patreon and since you

**`00:41:41`** made it this far thanks to you too for sticking around until the end and spending this time with me I really appreciate it and finally I'd like to wish you happy painting with math and bew my friend

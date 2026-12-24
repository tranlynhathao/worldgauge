// Boxes, the lens of the car's camera, and figures that walk or ride for those whom the video leaves out.

const EDGES = [[0,1],[2,3],[4,5],[6,7],[0,2],[1,3],[4,6],[5,7],[0,4],[1,5],[2,6],[3,7]];
export const corners = ([l, w, h]) => [...Array(8)].map((_, i) => [(i & 1 ? .5 : -.5)*l, (i & 2 ? .5 : -.5)*w, (i & 4 ? .5 : -.5)*h]);
export const edges = size => { const c = corners(size); return EDGES.map(([i, j]) => [c[i], c[j]]); };

/** Where a limb of two parts bends between its ends, towards `way`. */
function joint(a, b, one, two, way) {
  const line = b.map((v, i) => v - a[i]), long = Math.hypot(...line) || 1, far = Math.min(long, .999*(one + two)), dir = line.map(v => v/long);
  const x = (one*one - two*two + far*far)/(2*far), y = Math.sqrt(Math.max(0, one*one - x*x)), along = way.reduce((sum, v, i) => sum + v*dir[i], 0), side = way.map((v, i) => v - along*dir[i]), n = Math.hypot(...side) || 1;
  return a.map((v, i) => v + dir[i]*x + side[i]/n*y);
}

/**
 * Somebody who walks, or stands if they are slow, as limbs [from, to, radius, radius] in the frame of a box of this height.
 * `step` counts strides. A foot on the ground goes back as fast as the body goes on, so it does not slide.
 */
export function walker([, , h], step, stride, speed) {
  const limbs = [], put = (a, b, r, s = r) => limbs.push([a, b, r*h, s*h]), p = (x, y, z) => [x*h, y*h, (z - .5)*h];
  const much = Math.min(1, speed/.7), bob = .01*much*Math.cos(4*Math.PI*step), hip = .522 + bob - .03*much, lean = .022*much, reach = Math.min(.185, .3*stride/h)*much;
  for (const side of [-1, 1]) {
    const u = (step + (side > 0 ? .5 : 0))%1, t = (u - .6)/.4, x = u < .6 ? 1 - u/.3 : -1 + 2*t*t*(3 - 2*t), lift = u < .6 ? 0 : Math.sin(Math.PI*t)*much;
    const leg = p(0, side*.05, hip), foot = p(x*reach - .012, side*.05, .045 + .06*lift), knee = joint(leg, foot, .243*h, .243*h, [1, 0, 0]);
    put(leg, knee, .05, .036); put(knee, foot, .036, .023); put(foot, [foot[0] + .085*h, foot[1], foot[2] - (.022 - .03*lift)*h], .023, .017);
    const shoulder = p(lean, side*.118, .802 + bob), hand = p(lean + .03 - .62*x*reach, side*.145, .47 + bob + .1*Math.abs(x*reach)), elbow = joint(shoulder, hand, .172*h, .165*h, [-1, side*.25, 0]);
    put(shoulder, elbow, .029, .023); put(elbow, hand, .023, .016); put(hand, [hand[0] + .01*h, hand[1], hand[2] - .035*h], .017, .014);
  }
  put(p(0, -.035, hip + .012), p(0, .035, hip + .012), .068); put(p(.3*lean, 0, hip + .06), p(.8*lean, 0, .7 + bob), .068, .08); put(p(lean, -.05, .742 + bob), p(lean, .05, .742 + bob), .076);
  put(p(lean, -.1, .8 + bob), p(lean, .1, .8 + bob), .034); put(p(lean, 0, .81 + bob), p(lean + .008, 0, .87 + bob), .029); put(p(lean + .012, 0, .908 + bob), p(lean + .018, 0, .944 + bob), .05, .054);
  return limbs;
}

/** Somebody on a bicycle that has gone so many metres. */
export function rider([long, , h], far) {
  const limbs = [], floor = -h/2, wheel = .2*h, hub = Math.max(.25*h, Math.min(long/2 - wheel, .34*h)), put = (a, b, r, s = r) => limbs.push([a, b, r*h, s*h]), p = (x, y, z) => [x*h, y*h, floor + z*h];
  for (const x of [-hub, hub]) {
    const rim = a => [x + wheel*Math.cos(a), 0, floor + wheel + wheel*Math.sin(a)];
    for (let i = 0; i < 18; i++) put(rim(i*Math.PI/9), rim((i + 1)*Math.PI/9), .009);
    for (let i = 0; i < 3; i++) put(rim(i*Math.PI/3 - far/wheel), rim(i*Math.PI/3 - far/wheel + Math.PI), .003);
  }
  const front = [hub, 0, floor + wheel], back = [-hub, 0, floor + wheel], crank = p(-.02, 0, .17), saddle = p(-.11, 0, .53), neck = p(.2, 0, .5);
  for (const [a, b] of [[crank, saddle], [crank, neck], [saddle, neck], [back, crank], [back, saddle], [neck, front], [neck, p(.23, 0, .585)], [p(.23, -.13, .585), p(.23, .13, .585)]]) put(a, b, .01);
  for (const side of [-1, 1]) {
    const angle = -far/wheel/2.5 + (side > 0 ? Math.PI : 0), foot = p(-.02 + .095*Math.cos(angle), side*.06, .19 + .095*Math.sin(angle)), leg = p(-.1, side*.05, .56), knee = joint(leg, foot, .24*h, .24*h, [1, 0, .4]);
    put(leg, knee, .047, .034); put(knee, foot, .034, .022); put(foot, [foot[0] + .07*h, foot[1], foot[2] - .005*h], .02, .016);
    const shoulder = p(.06, side*.105, .8), hand = p(.225, side*.125, .595), elbow = joint(shoulder, hand, .15*h, .15*h, [-.2, side*.5, -1]); put(shoulder, elbow, .028, .022); put(elbow, hand, .022, .017);
  }
  put(p(-.1, -.03, .56), p(-.1, .03, .56), .064); put(p(-.09, 0, .6), p(.03, 0, .74), .066, .076); put(p(.045, -.05, .765), p(.045, .05, .765), .066); put(p(.07, 0, .81), p(.1, 0, .87), .028); put(p(.11, 0, .905), p(.118, 0, .935), .05, .052);
  return limbs;
}

/** The same lens as in the shaders, for what is drawn over the video. */
export class Lens {
  constructor(lens, size) { Object.assign(this, lens); this.size = size; }
  project([x, y, z]) {
    const side = Math.hypot(x, y), angle = Math.atan2(side, z);
    if (angle >= this.most) return null;
    const at = angle/this.most*(this.radius.length - 1), i = Math.floor(at), r = this.radius[i] + (this.radius[i+1] - this.radius[i])*(at - i);
    const [u, v] = side ? [x/side*r, y/side*r] : [0, 0], [c, d, e] = this.skew;
    return [(this.centre[0] + c*u + d*v)*this.scale - this.cropped[0], (this.centre[1] + e*u + v)*this.scale - this.cropped[1]];
  }
}

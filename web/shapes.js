// Boxes, the lens of the car's camera, and a figure for somebody whom the video leaves out.

const EDGES = [[0,1],[2,3],[4,5],[6,7],[0,2],[1,3],[4,6],[5,7],[0,4],[1,5],[2,6],[3,7]];
export const corners = ([l, w, h]) => [...Array(8)].map((_, i) => [(i & 1 ? .5 : -.5)*l, (i & 2 ? .5 : -.5)*w, (i & 4 ? .5 : -.5)*h]);
export const edges = size => { const c = corners(size); return EDGES.map(([i, j]) => [c[i], c[j]]); };

/** Points all over a standing figure that fills a box of this size, in the frame of the box. */
export function figure([, wide, high]) {
  const points = [], turn = Math.PI*(3 - Math.sqrt(5)), across = Math.min(wide, .42*high);
  const part = ([x, y, z], [X, Y, Z], thick, count) => {   // a rounded limb from one end to the other
    for (let i = 0; i < count; i++) {
      const t = (i + .5)/count, a = i*turn, r = thick*Math.sqrt(Math.max(.15, 1 - (2*t - 1)**4));
      points.push([x + (X - x)*t + r*Math.cos(a), y + (Y - y)*t + r*Math.sin(a), z + (Z - z)*t]);
    }
  };
  part([0, 0, .37*high], [0, 0, .5*high], .062*high, 60);
  part([0, 0, 0], [0, 0, .345*high], .1*high, 150);
  for (const side of [-1, 1]) {
    part([0, side*.055*high, -.5*high], [0, side*.05*high, .01*high], .045*high, 90);
    part([.02*high, side*across*.42, -.02*high], [0, side*.115*high, .32*high], .028*high, 60);
  }
  return points;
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

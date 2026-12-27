// Orthographic depth test. Also used for visibility samples for the clay material.
#include <algorithm>
#include <cmath>
extern "C" void draw(int n, int count, const int *tri, const double *pos,
                     const double *light, float *depth, float *image) {
  for(int i=0; i<count; ++i) {
    const int *idx=tri+i*3;
    auto a=pos+idx[0]*3, b=pos+idx[1]*3, c=pos+idx[2]*3;
    double x1=b[0]-a[0], y1=b[1]-a[1], x2=c[0]-a[0], y2=c[1]-a[1];
    double den=x1*y2-x2*y1;
    if(std::abs(den)<1e-10) continue;
    int x0=std::max(0,(int)std::ceil(std::min({a[0],b[0],c[0]})));
    int xend=std::min(n-1,(int)std::max({a[0],b[0],c[0]}));
    int y0=std::max(0,(int)std::ceil(std::min({a[1],b[1],c[1]})));
    int yend=std::min(n-1,(int)std::max({a[1],b[1],c[1]}));
    for(int y=y0; y<=yend; ++y) for(int x=x0; x<=xend; ++x) {
      double u=((x-a[0])*y2-(y-a[1])*x2)/den;
      double v=((y-a[1])*x1-(x-a[0])*y1)/den;
      double w=1-u-v;
      if(u<0 || v<0 || w<0) continue;
      float z=w*a[2]+u*b[2]+v*c[2];
      if(z<=depth[y*n+x]) continue;
      depth[y*n+x]=z;
      if(light) image[y*n+x]=den>0?0.12:w*light[idx[0]]+u*light[idx[1]]+v*light[idx[2]];
    }
  }
}

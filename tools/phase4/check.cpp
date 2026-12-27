// Independent build of Epic's native CPU runtime. No Emscripten bridge.
#include <type_traits>
#include <utility>
#include <riglogic/RigLogic.h>
#include <cmath>
#include <iostream>
#include <stdexcept>
void verify(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
int main(int argc,char** argv){
    if(argc!=2)return 2;
    auto stream=rl4::makeScoped<rl4::FileStream>(argv[1],rl4::FileStream::AccessMode::Read,rl4::FileStream::OpenMode::Binary);
    auto r=rl4::makeScoped<rl4::BinaryStreamReader>(stream.get());
    r->read();
    if(!rl4::Status::isOk()){std::cerr<<rl4::Status::get().message<<'\n';return 1;}
    auto rig=rl4::makeScoped<rl4::RigLogic>(r.get());
    auto v=rl4::makeScoped<rl4::RigInstance>(rig.get());
    std::cout<<r->getName().c_str()<<": "<<r->getRawControlCount()<<" raw, "<<r->getPSDCount()<<" PSD, "
        <<r->getJointCount()<<" joints, "<<r->getAnimatedMapCount()<<" maps, "<<r->getMeshCount()<<" meshes\n";
    for(unsigned m=0;m<r->getMeshCount();m++){
        auto n=r->getVertexPositionCount(m);
        verify(n==r->getSkinWeightsCount(m),"skin count");
        for(unsigned i=0;i<n;++i){
            float sum=0;
            for(auto w:r->getSkinWeightsValues(m,i)){sum+=w;verify(w>=0,"negative weight");}
            verify(std::abs(sum-1)<.00001,"weights");
            for(auto k:r->getSkinWeightsJointIndices(m,i))verify(k<r->getJointCount(),"bone index");
        }
        for(unsigned t=0;t<r->getBlendShapeTargetCount(m);++t){
            verify(r->getBlendShapeChannelIndex(m,t)<r->getBlendShapeChannelCount(),"channel");
            for(auto k:r->getBlendShapeTargetVertexIndices(m,t))verify(k<n,"delta");
        }
        std::cout<<r->getMeshName(m).c_str()<<' '<<n<<" vertices, "<<r->getFaceCount(m)<<" faces, "<<r->getBlendShapeTargetCount(m)<<" shapes\n";
    }
    for(unsigned f=0;f<=100;++f){
        for(unsigned i=0;i<v->getGUIControlCount();i++)
            v->setGUIControl(i,((i*3+f*7)%101)/100.0f);
        rig->mapGUIToRawControls(v.get());
        rig->calculate(v.get());
        auto s=v->getBlendShapeOutputs();
        auto j=v->getJointOutputs();
        auto a=v->getAnimatedMapOutputs();
        for(auto x:j)verify(std::isfinite(x),"joint");
        for(unsigned k=0;k<51;k++)verify(std::abs(s[k]-v->getGUIControl(k))<.00001,"GUI to shape");
        verify(std::abs(s[51]-s[43]*s[6])<.00001,"PSD");
        verify(std::abs(j[12]-14.9f*s[24])<.00002,"jaw rotation");
        verify(std::abs(a[0]-s[43])<.00001,"animated map");
    }
    std::cout<<"PASS 101 native control combinations\n";
}

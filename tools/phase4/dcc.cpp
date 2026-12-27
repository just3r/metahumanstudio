// Private Unreal DCC round trip. All working data belongs to the local user.
// The Studio web service never accepts or hosts these external DNA files.
#include <type_traits>
#include <utility>
#include <fstream>
#include <iostream>
#include <map>
#include <vector>
#include <cmath>
#include <string>
#include <algorithm>
#include <riglogic/RigLogic.h>
#include <dna/BinaryStreamWriter.h>
using U=uint16_t;
using I=uint32_t;
using V=dna::Vector3;
template<class T>using Vec=std::vector<T>;
template<class T>void put(std::ofstream& f,const T* data,size_t n){
    f.write(reinterpret_cast<const char*>(data),sizeof(T)*n);
}
template<class T>Vec<T> read(std::ifstream& f,size_t n){
    Vec<T> v(n);
    if(!f.read(reinterpret_cast<char*>(v.data()),sizeof(T)*n))throw std::runtime_error("Truncated fit");
    return v;
}
int main(int argc,char** argv){
    if(argc<4)return 2;
    const std::string mode=argv[1],dir=std::string(argv[3])+"/";
    auto in=rl4::makeScoped<rl4::FileStream>(argv[2],rl4::FileStream::AccessMode::Read,rl4::FileStream::OpenMode::Binary);
    auto r=rl4::makeScoped<rl4::BinaryStreamReader>(in.get());
    r->read();
    if(!rl4::Status::isOk()){std::cerr<<rl4::Status::get().message<<'\n';return 1;}
    rl4::Configuration cfg;
    cfg.rotationType=rl4::RotationType::Quaternions;
    cfg.floatingPointType=rl4::FloatingPointType::Float;
    auto rig=rl4::makeScoped<rl4::RigLogic>(r.get(),cfg);
    auto state=rl4::makeScoped<rl4::RigInstance>(rig.get());
    const auto nj=r->getJointCount(),nm=r->getMeshCount();
    if(r->getVertexPositionCount(0)!=24049||r->getFaceCount(0)!=24002)return 3;
    if(mode=="extract"){
        std::ofstream meta(dir+"structure.txt"),positions(dir+"neutral.bin",std::ios::binary);
        meta<<nj<<" "<<nm<<" "<<r->getLODCount()<<" "<<r->getFileFormatGeneration()<<" "<<r->getFileFormatVersion()<<"\n";
        const auto bind=rig->getNeutralJointValues();
        put(positions,bind.data(),bind.size());
        for(U j=0;j<nj;j++)meta<<r->getJointParentIndex(j)<<" "<<r->getJointName(j).c_str()<<"\n";
        for(U m=0;m<nm;m++){
            const I n=r->getVertexPositionCount(m),nc=r->getVertexNormalCount(m);
            meta<<n<<" "<<nc<<" "<<r->getMeshName(m).c_str()<<"\n";
            for(I i=0;i<n;++i){const auto v=r->getVertexPosition(m,i);put(positions,&v,1);}
            for(I i=0;i<nc;++i){const auto v=r->getVertexNormal(m,i);put(positions,&v,1);}
            // Triangulated position and normal indices for rebuilding neutral shading.
            Vec<I> corners;
            for(I f=0;f<r->getFaceCount(m);f++){
                auto face=r->getFaceVertexLayoutIndices(m,f);
                for(I i=2;i<face.size();i++){
                    for(auto id:{face[0],face[i-1],face[i]}){
                        auto q=r->getVertexLayout(m,id);
                        corners.push_back(q.position);corners.push_back(q.normal);
                    }
                }
            }
            const I number=corners.size();put(positions,&number,1);put(positions,corners.data(),number);
        }
        return positions.good()?0:4;
    }
    if(mode=="write"&&argc==6){
        std::ifstream fit(dir+"calibrated.bin",std::ios::binary);
        auto dest=rl4::makeScoped<rl4::FileStream>(argv[4],rl4::FileStream::AccessMode::Write,rl4::FileStream::OpenMode::Binary);
        auto w=pma::makeScoped<dna::BinaryStreamWriter>(dest.get());
        w->setFrom(r.get());
        w->setName(argv[5]);
        auto joints=read<V>(fit,nj);
        w->setNeutralJointTranslations(joints.data(),nj);
        for(U m=0;m<nm;m++){
            auto pos=read<V>(fit,r->getVertexPositionCount(m));
            auto normals=read<V>(fit,r->getVertexNormalCount(m));
            w->setVertexPositions(m,pos.data(),pos.size());
            w->setVertexNormals(m,normals.data(),normals.size());
        }
        if(fit.peek()!=EOF)return 5;
        w->write();
        if(!rl4::Status::isOk()){std::cerr<<rl4::Status::get().message<<'\n';return 1;}
        return 0;
    }
    if(mode=="solve"&&argc==5){
        std::ifstream clip(argv[4]);
        std::ofstream samples(dir+"samples.bin",std::ios::binary),weights(dir+"weights.bin",std::ios::binary);
        std::map<std::string,U> controls;
        for(U i=0;i<r->getGUIControlCount();i++)controls[r->getGUIControlName(i).c_str()]=i;
        I channels,frames;
        if(!(clip>>channels>>frames))return 7;
        Vec<U> selected;
        for(I i=0;i<channels;i++){
            std::string key;clip>>key;
            selected.push_back(controls.at(key));
        }
        Vec<U> parts{0,1,3,4};
        for(auto m:parts){
            const I n=r->getVertexPositionCount(m);
            for(I i=0;i<n;i++){
                auto ids=r->getSkinWeightsJointIndices(m,i);
                auto values=r->getSkinWeightsValues(m,i);
                const U cnt=ids.size();
                put(weights,&cnt,1);put(weights,ids.data(),cnt);put(weights,values.data(),cnt);
            }
        }
        for(I k=0;k<frames;k++){
            for(auto j:selected){float x;if(!(clip>>x))return 8;state->setGUIControl(j,x);}
            rig->mapGUIToRawControls(state.get());
            rig->calculate(state.get());
            auto values=state->getJointOutputs();
            auto shapes=state->getBlendShapeOutputs();
            put(samples,values.data(),values.size());
            for(auto m:parts){
                Vec<V> delta(r->getVertexPositionCount(m),V{0,0,0});
                for(U t=0;t<r->getBlendShapeTargetCount(m);t++){
                    const float w=shapes[r->getBlendShapeChannelIndex(m,t)];
                    if(w==0.f)continue;
                    auto idx=r->getBlendShapeTargetVertexIndices(m,t);
                    for(I i=0;i<idx.size();i++)delta[idx[i]]+=r->getBlendShapeTargetDelta(m,t,i)*w;
                }
                put(samples,delta.data(),delta.size());
            }
        }
        return samples.good()&&weights.good()?0:9;
    }
    return 2;
}

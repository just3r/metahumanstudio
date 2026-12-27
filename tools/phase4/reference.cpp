// Offline verification only: read trusted DCC export, evaluate named controls.
// No reference geometry, targets, skin weights or textures are exported.
#include <type_traits>
#include <utility>
#include <cmath>
#include <fstream>
#include <sstream>
#include <vector>
#include <set>
#include <algorithm>
#include <iostream>
#include <string>
#include <map>
#include <riglogic/RigLogic.h>
int main(int argc,char** argv){
    if(argc<2)return 2;
    auto stream=rl4::makeScoped<rl4::FileStream>(argv[1],rl4::FileStream::AccessMode::Read,rl4::FileStream::OpenMode::Binary);
    auto r=rl4::makeScoped<rl4::BinaryStreamReader>(stream.get());
    r->read();
    if(!rl4::Status::isOk()){std::cerr<<rl4::Status::get().message<<'\n';return 1;}
    auto rig=rl4::makeScoped<rl4::RigLogic>(r.get());
    auto v=rl4::makeScoped<rl4::RigInstance>(rig.get());
    std::cout<<"summary "<<r->getLODCount()<<" LOD "<<r->getGUIControlCount()<<" GUI "<<r->getRawControlCount()<<" raw "
       <<r->getPSDCount()<<" PSD "<<r->getJointCount()<<" joints "<<r->getAnimatedMapCount()<<" maps "
       <<r->getBlendShapeChannelCount()<<" shapes\n";
    for(unsigned i=0;i<r->getMeshCount();i++){
        if(r->getVertexPositionCount(i)>3000)
          std::cout<<"mesh "<<i<<" "<<r->getMeshName(i).c_str()<<" "<<r->getVertexPositionCount(i)<<"\n";
    }
    const auto inputs=r->getGUIToRawInputIndices(),outputs=r->getGUIToRawOutputIndices();
    for(unsigned i=0;i<inputs.size();i++){
        std::cout<<"route "<<r->getGUIControlName(inputs[i]).c_str()<<" "<<r->getRawControlName(outputs[i]).c_str()
          <<" "<<r->getGUIToRawFromValues()[i]<<" "<<r->getGUIToRawToValues()[i]<<" "<<r->getGUIToRawSlopeValues()[i]<<" "<<r->getGUIToRawCutValues()[i]<<"\n";
    }
    if(argc>2){
        std::ifstream obj(argv[2]);
        std::string line;
        std::vector<std::vector<double>> uv;
        std::map<int,std::set<int>> layout;
        std::set<std::vector<int>> faces;
        while(std::getline(obj,line)){
            std::istringstream s(line);
            std::string kind;
            s>>kind;
            if(kind=="vt"){double x,y;s>>x>>y;uv.push_back({x,y});}
            if(kind=="f"){
                std::vector<int> face;
                std::string c;
                while(s>>c){
                    auto k=c.find('/');
                    int i=std::stoi(c.substr(0,k))-1;
                    layout[i].insert(std::stoi(c.substr(k+1))-1);face.push_back(i);
                }
                std::sort(face.begin(),face.end());faces.insert(face);
            }
        }
        unsigned matching=0,mapped=0;
        double maxUV=0;
        for(unsigned i=0;i<r->getFaceCount(0);i++){
            std::vector<int> face;
            for(auto idx:r->getFaceVertexLayoutIndices(0,i)){
                auto vert=r->getVertexLayout(0,idx);
                face.push_back(vert.position);
                auto tc=r->getVertexTextureCoordinate(0,vert.textureCoordinate);
                double best=1e10;
                for(auto j:layout[vert.position])best=std::min(best,std::hypot(uv.at(j)[0]-tc.u,uv.at(j)[1]-tc.v));
                if(best<1e-5)mapped++;
                maxUV=std::max(best,maxUV);
            }
            std::sort(face.begin(),face.end());
            if(faces.count(face))matching++;
        }
        std::cout<<"Topology "<<matching<<" / "<<faces.size()<<", UV "<<mapped<<" max error "<<maxUV<<"\n";
        if(matching!=24002||mapped!=96008||maxUV>1e-5||faces.size()!=24002)return 10;
    }
    if(argc>3){
        std::map<std::string,unsigned> keys;
        for(unsigned i=0;i<r->getGUIControlCount();i++)keys[r->getGUIControlName(i).c_str()]=i;
        std::ifstream clip(argv[3]);
        int channels,frames;
        if(!(clip>>channels>>frames))return 3;
        std::vector<unsigned> selected;
        for(int i=0;i<channels;i++){
            std::string name; clip>>name;
            if(!keys.count(name)){std::cerr<<"missing "<<name<<'\n';return 4;}
            selected.push_back(keys[name]);
        }
        std::set<unsigned> activeJ,activeB,activeA;
        int animated=0;
        for(int k=0;k<frames;k++){
            for(auto j:selected){float x;if(!(clip>>x))return 5;v->setGUIControl(j,x);}
            rig->mapGUIToRawControls(v.get());
            rig->calculate(v.get());
            auto j=v->getJointOutputs(),b=v->getBlendShapeOutputs(),a=v->getAnimatedMapOutputs();
            bool moved=false;
            for(unsigned l=0;l<j.size();l++){
                if(!std::isfinite(j[l]))return 6;
                if(std::abs(j[l])>.00001f){activeJ.insert(l/9);moved=true;}
            }
            if(moved)animated++;
            for(unsigned l=0;l<b.size();l++){
                if(!std::isfinite(b[l]))return 7;
                if(std::abs(b[l])>.00001f)activeB.insert(l);
            }
            for(unsigned l=0;l<a.size();l++){
                if(!std::isfinite(a[l]))return 8;
                if(std::abs(a[l])>.00001f)activeA.insert(l);
            }
        }
        if(!activeA.size()||!activeB.size()||!activeJ.size())return 9;
        std::cout<<"PASS "<<channels<<" GUI axes, "<<frames<<" frames, "<<animated<<" moving, "
            <<activeJ.size()<<" joints, "<<activeB.size()<<" shapes, "<<activeA.size()<<" animated maps\n";
    }
}

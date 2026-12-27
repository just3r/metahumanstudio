// Local, single-LOD DNA authoring. Units: cm, degrees. Each viewer owns a
// separate WASM instance. No network, filesystem or user-supplied native data.
#include <type_traits>
#include <utility>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>
#include <emscripten/emscripten.h>
#include <dna/BinaryStreamReader.h>
#include <dna/BinaryStreamWriter.h>
#include <trio/streams/MemoryStream.h>
#include <riglogic/RigLogic.h>
using U = uint16_t;
using I = uint32_t;
using V = dna::Vector3;
template<class T> using Vec = std::vector<T>;
#define API extern "C" EMSCRIPTEN_KEEPALIVE
static auto stream = pma::makeScoped<trio::MemoryStream>();
static auto w = pma::makeScoped<dna::BinaryStreamWriter>(stream.get());
static auto reader = pma::makeScoped<dna::BinaryStreamReader>(stream.get());
static rl4::RigLogic* logic;
static rl4::RigInstance* instance;
static Vec<unsigned char> data;
static I mappings;
static Vec<U> sequence(U n) {
    Vec<U> a(n);
    std::iota(a.begin(), a.end(), 0);
    return a;
}
API void defineRig(const char* label, U raw, U pairs, const U* operands,
                   U joints, const V* pivots, const float* matrix, U maps, const U* drivers, U meshes) {
    w->setName(label);
    w->setDBName("Studio");
    w->setDBComplexity("Studio_Face_1");
    w->setMetaData("generator", "Studio local fit / OpenRigLogic");
    w->setGender(dna::Gender::other);
    w->setArchetype(dna::Archetype::other);
    w->setLODCount(1);
    w->setDBMaxLOD(0);
    w->setTranslationUnit(dna::TranslationUnit::cm);
    w->setRotationUnit(dna::RotationUnit::degrees);
    w->setCoordinateSystem({dna::Direction::right,dna::Direction::up,dna::Direction::front});
    w->setRotationSequence(dna::RotationSequence::xyz);
    using R=dna::RotationDirection;
    w->setRotationSign({R::positive,R::positive,R::positive});
    w->setFaceWindingOrder(dna::FaceWindingOrder::ccw);
    const U count=raw+pairs;
    auto ids=sequence(std::max({count,joints,maps,meshes,static_cast<U>(pairs*2)}));
    Vec<float> zero(ids.size(),0),one(ids.size(),1);
    w->setGUIToRawInputIndices(ids.data(),raw);
    w->setGUIToRawOutputIndices(ids.data(),raw);
    w->setGUIToRawFromValues(zero.data(),raw);
    w->setGUIToRawToValues(one.data(),raw);
    w->setGUIToRawSlopeValues(one.data(),raw);
    w->setGUIToRawCutValues(zero.data(),raw);
    Vec<U> rows(2*pairs);
    for(U i=0;i<rows.size();i++) rows[i]=raw+i/2;
    w->setPSDCount(pairs);
    w->setPSDRowIndices(rows.data(),rows.size());
    w->setPSDColumnIndices(operands,rows.size());
    w->setPSDValues(one.data(),rows.size());
    w->setJointIndices(0,ids.data(),joints);
    w->setLODJointMapping(0,0);
    w->setJointHierarchy(Vec<U>(joints,0).data(),joints);
    w->setNeutralJointTranslations(pivots,joints);
    w->setNeutralJointRotations(Vec<V>(joints,V{0,0,0}).data(),joints);
    w->setJointRowCount(joints*9);
    w->setJointColumnCount(count);
    Vec<U> output;
    Vec<float> values;
    for(U j=0;j<joints;j++){
        w->setJointTranslationRepresentation(j,dna::TranslationRepresentation::Vector);
        w->setJointRotationRepresentation(j,dna::RotationRepresentation::EulerAngles);
        w->setJointScaleRepresentation(j,dna::ScaleRepresentation::Vector);
        for(U a=0;a<6;a++){
            auto row=matrix+(j*6+a)*count;
            if(std::any_of(row,row+count,[](float v){return v!=0.f;})){
                output.push_back(9*j+a);
                values.insert(values.end(),row,row+count);
            }
        }
    }
    const U active=output.size();
    w->setJointGroupLODs(0,&active,1);
    w->setJointGroupInputIndices(0,ids.data(),count);
    w->setJointGroupOutputIndices(0,output.data(),active);
    w->setJointGroupValues(0,values.data(),values.size());
    w->setJointGroupJointIndices(0,ids.data()+1,joints-1);
    w->setMeshIndices(0,ids.data(),meshes);
    w->setLODMeshMapping(0,0);
    w->setBlendShapeChannelIndices(0,ids.data(),count);
    w->setLODBlendShapeChannelMapping(0,0);
    w->setBlendShapeChannelLODs(&count,1);
    w->setBlendShapeChannelInputIndices(ids.data(),count);
    w->setBlendShapeChannelOutputIndices(ids.data(),count);
    w->setAnimatedMapIndices(0,ids.data(),maps);
    w->setLODAnimatedMapMapping(0,0);
    w->setAnimatedMapLODs(&maps,1);
    w->setAnimatedMapInputIndices(drivers,maps);
    w->setAnimatedMapOutputIndices(ids.data(),maps);
    w->setAnimatedMapFromValues(zero.data(),maps);
    w->setAnimatedMapToValues(one.data(),maps);
    w->setAnimatedMapSlopeValues(one.data(),maps);
    w->setAnimatedMapCutValues(zero.data(),maps);
}
API void setLabel(U kind,U i,const char* s) {
    switch(kind){
        case 0: w->setRawControlName(i,s);w->setGUIControlName(i,s);break;
        case 1: w->setJointName(i,s);break;
        case 2: w->setBlendShapeChannelName(i,s);break;
        case 3: w->setAnimatedMapName(i,s);break;
        case 4: w->setMeshName(i,s);break;
    }
}
API void geometry(U m, I n, const V* vertices,const V* normals,const dna::TextureCoordinate* uv,
                  I faces,const I* triangles,U slots,const U* index,const float* weights) {
    w->setVertexPositions(m,vertices,n);
    w->setVertexNormals(m,normals,n);
    w->setVertexTextureCoordinates(m,uv,n);
    w->setMaximumInfluencePerVertex(m,slots);
    Vec<dna::VertexLayout> layout(n);
    // Descending indices allow the DNA writer to reserve each vector once.
    for(I i=n;i-- > 0;) {
        layout[i]={i,i,i};
        U cnt=1;
        while(cnt<slots && weights[i*slots+cnt]>0) ++cnt;
        w->setSkinWeightsJointIndices(m,i,index+i*slots,cnt);
        w->setSkinWeightsValues(m,i,weights+i*slots,cnt);
    }
    w->setVertexLayouts(m,layout.data(),n);
    for(I i=faces;i-- > 0;) w->setFaceVertexLayoutIndices(m,i,triangles+3*i,3);
}
API void target(U m,U t,U channel,I n,const V* delta) {
    Vec<I> ids;
    Vec<V> offsets;
    for(I i=0;i<n;i++){
        auto v=delta[i];
        if(std::abs(v.x)+std::abs(v.y)+std::abs(v.z)>0.00005f){
            ids.push_back(i); offsets.push_back(v);
        }
    }
    w->setMeshBlendShapeChannelMapping(mappings++,m,channel);
    w->setBlendShapeChannelIndex(m,t,channel);
    w->setBlendShapeTargetVertexIndices(m,t,ids.data(),ids.size());
    w->setBlendShapeTargetDeltas(m,t,offsets.data(),offsets.size());
}
static Vec<Vec<V>> positions;
struct Transform {
    float xx,xy,xz,yx,yy,yz,zx,zy,zz;
    V offset;
    V rotate(V p) const {
        return {xx*p.x+xy*p.y+xz*p.z, yx*p.x+yy*p.y+yz*p.z, zx*p.x+zy*p.y+zz*p.z};
    }
    void update(V rest,const float* o){
        const float k=0.01745329251994f;
        const float a=std::cos(o[3]*k),b=std::sin(o[3]*k);
        const float c=std::cos(o[4]*k),d=std::sin(o[4]*k);
        const float e=std::cos(o[5]*k),f=std::sin(o[5]*k);
        xx=e*c;xy=e*d*b-f*a;xz=e*d*a+f*b;
        yx=f*c;yy=f*d*b+e*a;yz=f*d*a-e*b;
        zx=-d;zy=c*b;zz=c*a;
        offset=rest-rotate(rest)+V{o[0],o[1],o[2]};
    }
};
static Vec<Transform> bones;
API I finishRig(){
    w->write();
    if(!rl4::Status::isOk())return 0;
    w.reset();
    data.resize(stream->size());
    stream->seek(0);
    stream->read(reinterpret_cast<char*>(data.data()),data.size());
    stream->seek(0);
    reader->read();
    if(!rl4::Status::isOk())return 0;
    rl4::Configuration cfg;
    cfg.calculationType=rl4::CalculationType::Scalar;
    cfg.floatingPointType=rl4::FloatingPointType::Float;
    logic=rl4::RigLogic::create(reader.get(),cfg);
    instance=rl4::RigInstance::create(logic);
    bones.resize(reader->getJointCount());
    positions.resize(reader->getMeshCount());
    for(U m=0;m<positions.size();m++)positions[m].resize(reader->getVertexPositionCount(m));
    return data.size();
}
API const unsigned char* dnaBytes(){return data.data();}
API const char* errorMessage(){return rl4::Status::get().message;}
API const float* joints(){return instance->getJointOutputs().data();}
API const float* shapes(){return instance->getBlendShapeOutputs().data();}
API const float* animated(){return instance->getAnimatedMapOutputs().data();}
API float* controls(){return instance->getRawControlValues().data();}
API void calculate(){
    logic->calculate(instance);
    for(U j=0;j<bones.size();j++) bones[j].update(reader->getNeutralJointTranslation(j),joints()+9*j);
}
// All geometry, morphs, skin weights and pivots are read back from serialized DNA.
API const V* skin(U m){
    auto& p=positions[m];
    const auto x=reader->getVertexPositionXs(m),y=reader->getVertexPositionYs(m),z=reader->getVertexPositionZs(m);
    for(I i=0;i<p.size();i++)p[i]={x[i],y[i],z[i]};
    for(U t=0;t<reader->getBlendShapeTargetCount(m);t++){
        const float s=shapes()[reader->getBlendShapeChannelIndex(m,t)];
        if(s==0)continue;
        const auto ids=reader->getBlendShapeTargetVertexIndices(m,t);
        const auto dx=reader->getBlendShapeTargetDeltaXs(m,t),dy=reader->getBlendShapeTargetDeltaYs(m,t),dz=reader->getBlendShapeTargetDeltaZs(m,t);
        for(I i=0;i<ids.size();i++)p[ids[i]]+=V{dx[i]*s,dy[i]*s,dz[i]*s};
    }
    for(I i=0;i<p.size();i++){
        const auto indices=reader->getSkinWeightsJointIndices(m,i);
        const auto weights=reader->getSkinWeightsValues(m,i);
        V v={0,0,0};
        for(U k=0;k<indices.size();k++){
            const auto& b=bones[indices[k]];
            v+=(b.rotate(p[i])+b.offset)*weights[k];
        }
        p[i]=v*0.01f;
    }
    return p.data();
}

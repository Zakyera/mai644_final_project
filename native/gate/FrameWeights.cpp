#include "FrameWeights.h"
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <glog/logging.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
namespace learned {
namespace {
using Frame = std::unordered_map<int64_t,float>;
std::map<int64_t,Frame> pending;
std::map<int64_t,Frame> keyframes;
std::map<int64_t,int64_t> stamps;
std::mutex guard;
int fd=-1;
int64_t last=0;
void transmit(const void* ptr,size_t count) {
  auto p=static_cast<const char*>(ptr);
  while (count) {auto n=send(fd,p,count,MSG_NOSIGNAL); CHECK_GT(n,0)<<strerror(errno); p+=n; count-=n;}
}
}
bool enabled() {
  static const std::string mode(std::getenv("WEIGHT_MODE")?std::getenv("WEIGHT_MODE"):"normal");
  return mode!="normal";
}
void scores(int64_t prev,int64_t cur,const std::vector<Row>& rows) {
  std::vector<float> weights(rows.size());
  if (fd<0) {
    fd=socket(AF_UNIX,SOCK_STREAM,0);CHECK_GE(fd,0);
    sockaddr_un a{};a.sun_family=AF_UNIX;strcpy(a.sun_path,"/ipc/weights.sock");
    CHECK_EQ(connect(fd,reinterpret_cast<sockaddr*>(&a),sizeof(a)),0)<<strerror(errno);
  }
  uint32_t n=rows.size();
  transmit(&prev,8);transmit(&cur,8);transmit(&n,4);transmit(rows.data(),rows.size()*sizeof(Row));
  int64_t echo=0;CHECK_EQ(recv(fd,&echo,8,MSG_WAITALL),8);CHECK_EQ(echo,cur);
  if(n) CHECK_EQ(recv(fd,weights.data(),n*4,MSG_WAITALL),n*4);
  Frame frame;
  for(size_t i=0;i<rows.size();++i) {
    CHECK(std::isfinite(weights[i])&&weights[i]>=0&&weights[i]<=1);
    CHECK(frame.emplace(int64_t(rows[i][5]),weights[i]).second);
  }
  std::lock_guard<std::mutex> lk(guard);
  CHECK_GT(cur,last);last=cur;pending.emplace(cur,std::move(frame));
}
void keyframe(int64_t id,int64_t stamp) {
  if(!enabled()) return;
  std::lock_guard<std::mutex> lk(guard);
  auto it=pending.find(stamp);
  CHECK(it!=pending.end())<<"Missing scores for backend frame "<<id<<" at "<<stamp;
  CHECK(keyframes.emplace(id,std::move(it->second)).second);
  stamps[id]=stamp;
  pending.erase(pending.begin(),std::next(it));
}
float lookup(int64_t k,int64_t id) {
  auto f=keyframes.find(k);
  if(f==keyframes.end()) {CHECK_EQ(k,0);return 1.f;}
  auto hit=f->second.find(id);
  return hit==f->second.end()?1.f:hit->second;
}
void record_use(int64_t k,int64_t id,float w) {
  static std::ofstream out("/output/observation_weights.csv");
  static bool init=false;
  if(!init){CHECK(out.good());out<<"keyframe,stamp,landmark,scored,weight\n"<<std::setprecision(9);init=true;}
  auto f=keyframes.find(k);
  bool found=f!=keyframes.end() && f->second.count(id);
  out<<k<<','<<(stamps.count(k)?stamps.at(k):0)<<','<<id<<','<<found<<','<<w<<'\n';
  // flush once per newly used keyframe for auditing and clean termination
  static int64_t latest=-1;if(k>latest){out.flush();latest=k;}
}
}

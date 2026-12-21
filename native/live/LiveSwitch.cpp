// Loaded in the native Kimera ROS library. The normal pose and estimator state
// remain available unchanged. PoseStamped avoids recycling an invalid covariance.
#include <ros/ros.h>
#include <geometry_msgs/PoseStamped.h>
#include <nav_msgs/Odometry.h>
#include <Eigen/Geometry>
#include <fcntl.h>
#include <unistd.h>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <thread>
#include <deque>
#include <memory>
#include <cstdlib>
#include <atomic>
namespace cv_switch {
using NS = int64_t;
using Vec = Eigen::Vector3d;
using Rot = Eigen::Matrix3d;
using Msg = geometry_msgs::PoseStamped;
constexpr NS budget = 1000000000LL;
NS mono(){return std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::steady_clock::now().time_since_epoch()).count();}
struct Wire {NS stamp, ready, idx, lost, bad; double m[12];};
static_assert(sizeof(Wire)==136,"MAC pose wire size");
struct Pose {
  Vec p=Vec::Zero(); Rot r=Rot::Identity();
  Vec prism(const Vec& lever)const{return p+r*lever;}
};
struct Observation {Pose pose; NS ready,idx,lost,bad;};
struct Item {Msg msg; Pose pose; NS stamp, arrival;};
struct Arm {ros::Publisher pub; Vec p=Vec::Zero(); Item prev; bool initialized=false;};
class Switch {
  int fd=-1;
  long offset=0;
  std::map<NS,Observation> mac;
  std::deque<Item> queue;
  std::mutex mu;
  std::atomic<bool> stop{false};
  std::thread poller;
  Arm now,delayed;
  ros::Publisher current;
  std::ofstream committed;
  std::ofstream log;
  Vec lever;
  NS high=-1;
  void readNew(){
    Wire w;
    while(pread(fd,&w,sizeof(w),offset)==sizeof(w)){
      offset+=sizeof(w);
      if(w.stamp<=high||w.ready>mono()||w.bad<0||w.bad>1)throw std::runtime_error("invalid live MAC record");
      high=w.stamp;
      Observation o;
      o.ready=w.ready;o.idx=w.idx;o.lost=w.lost;o.bad=w.bad;
      for(int i=0;i<3;i++){for(int j=0;j<3;j++)o.pose.r(i,j)=w.m[i*4+j];o.pose.p[i]=w.m[i*4+3];}
      if(!o.pose.p.allFinite()||!o.pose.r.allFinite())throw std::runtime_error("nonfinite MAC pose");
      mac.emplace(w.stamp,o);
    }
  }
  void emit(Arm &arm,const Item& b,int branch){
    Msg out=b.msg;
    Vec dx=Vec::Zero();
    int status=0;
    double gap=-1,dk=-1,dm=-1;
    NS ma=0,mb=0,from=0;
    if(!arm.initialized){arm.p=b.pose.p;arm.initialized=true;}
    else{
      const auto &a=arm.prev;
      from=a.stamp;
      if(b.stamp<=a.stamp)throw std::runtime_error("nonmonotonic Kimera time");
      dx=b.pose.p-a.pose.p;
      auto i=mac.find(a.stamp),j=mac.find(b.stamp);
      dk=(b.pose.prism(lever)-a.pose.prism(lever)).norm();
      status=1; // unavailable, late, or a gap
      if(i!=mac.end()&&j!=mac.end()){
        const auto &l=i->second,&r=j->second;
        ma=l.ready;mb=r.ready;
        if(mb<=b.arrival+(branch?budget:0)){
          if(l.bad||r.bad||l.lost!=r.lost)status=2;
          else{
            dm=(r.pose.prism(lever)-l.pose.prism(lever)).norm();
            gap=std::abs(dk-dm);
            status=3;
            if(gap>0.020){
              dx=a.pose.r*(l.pose.r.transpose()*(r.pose.p-l.pose.p));
              status=4;
            }
          }
        }
      }
      arm.p+=dx;
    }
    arm.prev=b;
    out.pose.position.x=arm.p.x();out.pose.position.y=arm.p.y();out.pose.position.z=arm.p.z();
    arm.pub.publish(out);
    log<<branch<<' '<<from<<' '<<b.stamp<<' '<<b.arrival<<' '<<ma<<' '<<mb<<' '<<mono()<<' '<<status
       <<' '<<dk<<' '<<dm<<' '<<gap<<' '<<arm.p.x()<<' '<<arm.p.y()<<' '<<arm.p.z()<<std::endl;
  }
  void service(){
    readNew();
    while(!queue.empty()){
      auto &b=queue.front();
      if(delayed.initialized && high<b.stamp && mono()<b.arrival+budget)break;
      emit(delayed,b,1);
      queue.pop_front();
      const auto earlier=mac.lower_bound(delayed.prev.stamp);
      mac.erase(mac.begin(),earlier);
    }
  }
 public:
  Switch(){
    fd=open("/stream/mac.bin",O_RDONLY);
    if(fd<0)throw std::runtime_error("missing live input");
    std::ifstream cal("/output/lever.txt");
    if(!(cal>>lever[0]>>lever[1]>>lever[2]))throw std::runtime_error("missing prism calibration");
    log.open("/output/decisions.txt");
    log<<std::setprecision(17);
    ros::NodeHandle nh;
    now.pub=nh.advertise<Msg>("/cv_switch/immediate",200,true);
    delayed.pub=nh.advertise<Msg>("/cv_switch/bounded",200,true);
    current=nh.advertise<Msg>("/cv_switch/current",200,true);
    committed.open("/output/current.txt");
    committed<<std::setprecision(17);
    poller=std::thread([this]{
      while(!stop.load()){
        { std::lock_guard<std::mutex> guard(mu); if(!queue.empty())service(); }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
    });
  }
  ~Switch(){stop=true;if(poller.joinable())poller.join();if(fd>=0)close(fd);}
  void on(const nav_msgs::Odometry& msg){
    Item b;b.arrival=mono();b.stamp=msg.header.stamp.toNSec();b.msg.header=msg.header;b.msg.pose=msg.pose.pose;
    const auto &p=b.msg.pose.position;const auto &q=b.msg.pose.orientation;
    b.pose.p=Vec(p.x,p.y,p.z);
    b.pose.r=Eigen::Quaterniond(q.w,q.x,q.y,q.z).normalized().toRotationMatrix();
    std::lock_guard<std::mutex> guard(mu);
    readNew();
    emit(now,b,0);
    queue.push_back(b);
    service();
    // Apply the last completed translation correction to the current
    // normal pose. The estimator never waits and never rewrites a pose.
    // Rotations are always native, so the accumulated delta lives in
    // the same world coordinate system for every subsequent step.
    Msg corrected=b.msg;
    const Vec position=b.pose.p+(delayed.p-delayed.prev.pose.p);
    corrected.pose.position.x=position.x();
    corrected.pose.position.y=position.y();
    corrected.pose.position.z=position.z();
    current.publish(corrected);
    committed<<b.stamp<<' '<<delayed.prev.stamp<<' '<<b.arrival<<' '<<mono()<<' '
             <<position.x()<<' '<<position.y()<<' '<<position.z()<<std::endl;
  }
};
static std::unique_ptr<Switch> live;
void initialize(){if(getenv("CV_SWITCH_ENABLE") && !live)live.reset(new Switch());}
void onNative(const nav_msgs::Odometry& msg){if(live)live->on(msg);}
}

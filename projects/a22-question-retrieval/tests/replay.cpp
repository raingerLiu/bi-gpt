// Re-tokenize the original stream in document order. Index postings are used
// only for equality checks, never as input positions for scoring.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

using namespace std;
using U = uint32_t;
constexpr U slots = 1u << 22;
void require(bool ok, const char* msg) {
    if (!ok) throw runtime_error(msg);
}
vector<U> read_words(ifstream& file, U count) {
    vector<U> x(count);
    require(bool(file.read(reinterpret_cast<char*>(x.data()), size_t(count)*4)), "short index");
    return x;
}
unsigned char normalized(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c+32;
    return ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) ? c : 0;
}
U bucket(const string& key) {
    U h=0;
    for (unsigned char c:key) {
        h=(h+c)*1025u;
        h^=h>>6;
    }
    h*=9;
    h^=h>>11;
    h*=32769;
    return (h^(h>>16))%slots;
}

struct Result {
    int score;
    U start, span, count, doc, lo=0, hi=0;
    string signature;
    bool operator<(const Result& other) const {
        if (score!=other.score) return score>other.score;
        return tie(span,doc,start)<tie(other.span,other.doc,other.start);
    }
};
struct Ranking {
    vector<Result> top;

    // Incrementally keep the five best distinct signatures. A discarded
    // signature can only re-enter the list via a strictly better occurrence.
    void consider(Result r, const string& text) {
        if (top.size()==5 && !(r<top.back())) return;
        U mid=r.start+r.span/2;
        r.hi=min<U>(text.size(),max<U>(256,mid+128));
        r.lo=r.hi>256 ? r.hi-256 : 0;
        // Frozen search only shifts back to fill the right edge when
        // the complete segment itself is longer than 256 bytes.
        if (text.size()<=256 && mid>128) r.lo=mid-128;
        for (U j=mid>=48 ? mid-48 : 0; j<min<U>(text.size(),mid+48); ++j)
            if (auto c=normalized(text[j])) r.signature+=char(c);
        for (auto it=top.begin(); it!=top.end(); ++it) {
            if (it->signature!=r.signature) continue;
            if (!(r<*it)) return;
            top.erase(it);
            break;
        }
        top.insert(lower_bound(top.begin(),top.end(),r),r);
        if (top.size()>5) top.pop_back();
    }
    void print() const {
        cout<<top.size();
        for (const auto& r:top)
            cout<<' '<<r.doc<<' '<<r.lo<<' '<<r.hi<<' '<<r.score<<' '
                <<r.start<<' '<<r.span<<' '<<r.count;
        cout<<'\n';
    }
};

struct Hit { U id,begin,end; };
struct Query {
    vector<int> points;
    vector<Hit> hits, active;
    Ranking single, multi;
    U total=0, documents=0;

    void score(U doc, const string& text) {
        total+=hits.size();
        ++documents;
        Result a{}, b{};
        active.clear();
        // Right-to-left sweep: keep only the first occurrence per distinct
        // feature within 144 bytes. Every additional term gains at least 20
        // points and loses at most 6, so partial prefixes cannot beat this set.
        for (auto it=hits.rbegin();it!=hits.rend();++it) {
            const Hit h=*it;
            Result one{points[h.id],h.begin,h.end-h.begin,1,doc,0,0,{}};
            if (one<a) a=one;
            active.erase(remove_if(active.begin(),active.end(),[h](Hit k) {
                return k.id==h.id || k.end>h.begin+144;
            }),active.end());
            active.push_back(h);
            Result many=one;
            many.span=active.front().end-h.begin;
            many.count=active.size();
            for (U j=1; j<active.size(); ++j) {
                many.score+=points[active[j-1].id];
                many.score+=2*(active[j].id+1==active[j-1].id);
            }
            if (many.count>1)
                many.score+=2*((many.span<=32)+(many.span<=64)+(many.span<=96));
            if (many<b) b=many;
        }
        single.consider(a,text);
        multi.consider(b,text);
        hits.clear();
    }
};

int main(int argc,char** argv) try {
    require(argc==3,"usage: replay final.bin index");
    ifstream raw(argv[1],ios::binary), ix(argv[2],ios::binary);
    auto meta=read_words(ix,4);
    require(meta[0]==0x22310001 && meta[2]>1,"index magic");
    auto boundary=read_words(ix,meta[2]);
    auto prefix=read_words(ix,slots+1), cursor=prefix;
    auto posts=read_words(ix,meta[3]);
    require(ix.peek()==EOF && prefix[0]==0 && prefix.back()==posts.size() &&
            is_sorted(prefix.begin(),prefix.end()),"index layout");
    U count;
    require(bool(cin>>count),"no requests");
    vector<Query> queries(count);
    vector<bool> requested(slots);
    unordered_map<string,vector<pair<U,U>>> ids;
    for (U i=0; i<count; ++i) {
        U n;
        require(bool(cin>>n) && n<=32,"term count");
        for (U j=0; j<n; ++j) {
            string key;
            int weight;
            require(bool(cin>>key>>weight) && weight>=3,"term weight");
            requested[bucket(key)]=true;
            queries[i].points.push_back(4*weight+8);
            ids[key].emplace_back(i,j);
        }
    }
    string doc, key;
    vector<U> touched;
    U offset=0, total=0;
    for (U d=0; d+1<boundary.size(); ++d) {
        require(boundary[d]==offset && getline(raw,doc,'\0') && !doc.empty(),"segment");
        for (int j=0;j<7;++j) require(raw.get()==0,"separator");
        for (U j=0; j<doc.size();) {
            U start=j;
            key.clear();
            while (j<doc.size()) {
                auto c=normalized(doc[j++]);
                if (!c) break;
                key+=char(c);
            }
            if (key.size()<3 || key.size()>32) continue;
            if (key.size()>=5 && key.back()=='s' && key[key.size()-2]!='s') key.pop_back();
            U h=bucket(key);
            require(cursor[h]<prefix[h+1] && posts[cursor[h]++]==offset+start,"posting");
            ++total;
            if (!requested[h]) continue;
            auto it=ids.find(key);
            if (it==ids.end()) continue;
            for (auto [q,k]:it->second) {
                auto& v=queries[q].hits;
                if (v.empty()) touched.push_back(q);
                v.push_back({k,start,start+U(key.size())});
            }
        }
        for (U q:touched) queries[q].score(d,doc);
        touched.clear();
        offset+=doc.size()+8;
    }
    require(raw.peek()==EOF && offset==meta[1] && offset==boundary.back() &&
            total==posts.size(),"trailing data");
    cout<<boundary.size()-1<<' '<<total<<'\n';
    for (const auto& q:queries) {
        cout<<q.total<<' '<<q.documents<<'\n';
        q.multi.print();
        q.single.print();
    }
    return 0;
} catch (const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}

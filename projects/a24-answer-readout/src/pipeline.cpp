// Compiled after the exact retrieval and readout implementations, excluding their CLI mains.
int main(int argc,char** argv){
    if(argc!=7)return 2;
    Big t=nanos();
    Engine e(argv+1);
    vector<I> weights(SIZE);
    ifstream binary(argv[5],ios::binary);
    if(!binary.read((char*)weights.data(),SIZE*sizeof(I))||binary.peek()!=EOF)return 3;
    ifstream input(argv[4]);
    ofstream out(argv[6]);
    string q;
    Big loaded=nanos();
    while(getline(input,q)){
        auto begin=nanos(CLOCK_MONOTONIC);
        e.run(q,7);
        Sample s;
        s.q=q;
        for(auto r:e.best)s.v.push_back({r.x,r.y,r.d,r.center,r.score});
        auto pool=extract(s,s.q,e.index,false);
        vector<pair<I,U>> choices;
        for(auto& [w,c]:pool)choices.emplace_back(-c.value(weights),c.start);
        U n=min(5u,U(choices.size()));
        partial_sort(choices.begin(),choices.begin()+n,choices.end());
        string copy;
        for(U i=0;i<n;i++){
            U p=choices[i].second;
            while(valid(e.index.text[p]))copy+=char(e.index.text[p++]);
            copy+=' ';
        }
        Big total=nanos(CLOCK_MONOTONIC)-begin;
        out<<total<<' '<<pool.size()<<' '<<n;
        for(U i=0;i<n;i++)out<<' '<<choices[i].second<<' '<<-choices[i].first;
        out<<' '<<copy<<'\n';
    }
    out.close();
    if(!input.eof()||!out)return 4;
    cout<<loaded-t<<' '<<nanos()-loaded<<' '<<peak()<<'\n';
}

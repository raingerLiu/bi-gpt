// Frozen A29 independent bit beam, receiving only the length-prefixed prompt.
#include "independent29.hpp"

int main() try {
    for (int n=cin.get();n!=EOF;n=cin.get()) {
        string prompt(n,'\0');
        check(n>0 && cin.read(prompt.data(),n),"context");
        search(prompt,1);
    }
    check(cin.eof(),"input");
} catch(const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}

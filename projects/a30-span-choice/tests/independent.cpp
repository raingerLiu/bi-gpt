// Reuse the verified A29 integer beam. Calibration never supplies a target
// or table proposal to this process. Input records are length and raw context.
#include "independent29.hpp"

int main() try {
    for (int n=cin.get();n!=EOF;n=cin.get()) {
        check(n>=1 && n<=128,"context length");
        string prompt(n,'\0');
        check(bool(cin.read(prompt.data(),n)) && prompt.back()==' ',"context");
        search(prompt,1);
    }
    check(cin.eof(),"prompt stream");
} catch (const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}

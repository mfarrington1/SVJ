// svj_constituent_dump_test.cc
// ============================
// Driver for tests/test_constituent_dump.py: runs svj_constituent_dump.h on
// events read from a text file, with no PYTHIA involved.
//
//   svj_constituent_dump_test <events.txt> <dump prefix> [key=value ...]
//
// events.txt: a line `event` starts an event; every other non-empty line is
// one particle,
//   pdgId charge3 px py pz e xProd yProd decayedMother isFinal
// (GeV, mm; decayedMother is the 0-based index within the event, or -1).
// key=value overrides a field of DumpSelection, e.g. constituentPtMin=0.

#include "svj_constituent_dump.h"
#include <algorithm>
#include <iostream>
#include <sstream>

int main(int argc, char* argv[]) {
  if (argc < 3) {
    std::cerr << "usage: svj_constituent_dump_test <events.txt> <prefix> [key=value ...]\n";
    return 2;
  }
  svjdump::DumpSelection selection;
  // crossSections=sigma:error:nGenerated[,sigma:error:nGenerated...] gives one
  // estimate per thread [pb]; their combination is written with the dump.
  std::vector<svjdump::CrossSectionEstimate> crossSectionPerThread;
  for (int i = 3; i < argc; ++i) {
    const std::string argument = argv[i];
    const size_t equals = argument.find('=');
    if (equals == std::string::npos) { std::cerr << "bad option " << argument << "\n"; return 2; }
    const std::string key = argument.substr(0, equals);
    if (key == "crossSections") {
      std::istringstream estimates(argument.substr(equals + 1));
      std::string oneEstimate;
      while (std::getline(estimates, oneEstimate, ',')) {
        std::replace(oneEstimate.begin(), oneEstimate.end(), ':', ' ');
        std::istringstream fields(oneEstimate);
        svjdump::CrossSectionEstimate estimate;
        if (!(fields >> estimate.sigmaPb >> estimate.sigmaErrPb >> estimate.nGenerated)) {
          std::cerr << "bad cross section " << oneEstimate << "\n"; return 2;
        }
        crossSectionPerThread.push_back(estimate);
      }
      continue;
    }
    const double value = std::stod(argument.substr(equals + 1));
    if      (key == "jetR")                 selection.jetR = value;
    else if (key == "softDropZCut")         selection.softDropZCut = value;
    else if (key == "softDropBeta")         selection.softDropBeta = value;
    else if (key == "jetPtMin")             selection.jetPtMin = value;
    else if (key == "jetAbsEtaMax")         selection.jetAbsEtaMax = value;
    else if (key == "constituentPtMin")     selection.constituentPtMin = value;
    else if (key == "constituentAbsEtaMax") selection.constituentAbsEtaMax = value;
    else if (key == "muonPtMin")            selection.muonPtMin = value;
    else if (key == "muonAbsEtaMax")        selection.muonAbsEtaMax = value;
    else if (key == "d0MaxMm")              selection.d0MaxMm = value;
    else if (key == "minJets")              selection.minJets = static_cast<int>(value);
    else { std::cerr << "unknown option " << key << "\n"; return 2; }
  }

  std::ifstream input(argv[1]);
  if (!input.is_open()) { std::cerr << "cannot read " << argv[1] << "\n"; return 2; }

  std::vector<std::vector<svjdump::TruthParticle>> events;
  std::string line;
  while (std::getline(input, line)) {
    if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
    if (line.rfind("event", 0) == 0) { events.emplace_back(); continue; }
    if (events.empty()) { std::cerr << "particle before the first `event` line\n"; return 2; }
    std::istringstream fields(line);
    svjdump::TruthParticle p;
    int isFinal = 0;
    if (!(fields >> p.pdgId >> p.charge3 >> p.px >> p.py >> p.pz >> p.e
                 >> p.xProd >> p.yProd >> p.decayedMother >> isFinal)) {
      std::cerr << "bad particle line: " << line << "\n";
      return 2;
    }
    p.isFinal = isFinal != 0;
    events.back().push_back(p);
  }

  svjdump::DumpBuffers buffers;
  int64_t nDumped = 0;
  for (size_t row = 0; row < events.size(); ++row)
    if (svjdump::appendDumpEvent(events[row], selection, static_cast<int>(row), buffers))
      ++nDumped;
  const int64_t nEvents = static_cast<int64_t>(events.size());
  if (crossSectionPerThread.empty()) {
    svjdump::writeDump(argv[2], buffers, {nEvents, nEvents, nEvents, nDumped});
  } else {
    const svjdump::CrossSectionEstimate crossSection =
        svjdump::combineCrossSections(crossSectionPerThread);
    svjdump::writeDump(argv[2], buffers, {nEvents, nEvents, nEvents, nDumped}, &crossSection);
  }
  return 0;
}
